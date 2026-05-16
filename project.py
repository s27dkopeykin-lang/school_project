import zipfile
import pandas as pd
import numpy as np
import os
import requests
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import precision_at_k
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import scipy.sparse as sp


zip_path = 'ml-latest-small.zip'

with zipfile.ZipFile(zip_path, 'r') as z:
    ratings = pd.read_csv(z.open("ml-latest-small/ratings.csv"))
    mov = pd.read_csv(z.open("ml-latest-small/movies.csv"))
    tags = pd.read_csv(z.open("ml-latest-small/tags.csv"))
    links = pd.read_csv(z.open("ml-latest-small/links.csv"))

print(f"Оценок: {len(ratings)}")
print(f"Фильмов: {len(mov)}")
print(f"Тегов: {len(tags)}")

ratings = ratings.sort_values("timestamp")

bord_tr_ts = int(len(ratings) * 0.8)
train = ratings.iloc[:bord_tr_ts]
test = ratings.iloc[bord_tr_ts:]

pop = train.groupby("movieId")["rating"].count().sort_values(ascending=False)

mov["genres"] = mov["genres"].str.split("|")

tg_gr = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reset_index()

mov = mov.merge(tg_gr, on="movieId", how="left")
mov["tag"] = mov["tag"].fillna("")

tfidf = TfidfVectorizer(max_features=500)
all_tags = tfidf.fit_transform(mov["tag"])


mov["imdbId"] = mov["movieId"].map(
    links.set_index("movieId")["imdbId"]
).fillna(0).astype(int)

mov["tmdbId"] = mov["movieId"].map(
    links.set_index("movieId")["tmdbId"]
).fillna(0).astype(int)



dataset = Dataset()

dataset.fit(
    users=ratings["userId"].unique(),
    items=ratings["movieId"].unique()
)
us_id, us_feat, it_id, it_feat = dataset.mapping()

inv_item_id_map = {v: k for k, v in it_id.items()}
(interactions_train, weights_train) = dataset.build_interactions(
    [(row.userId, row.movieId, row.rating)
     for _, row in train.iterrows()]
)

(interactions_test, _) = dataset.build_interactions(
    [(row.userId, row.movieId)
     for _, row in test.iterrows()]
)


real_scored_movies = mov[mov["movieId"].isin(ratings["movieId"].unique())]


genre = set(g for genres in real_scored_movies["genres"] for g in genres)
dataset.fit_partial(item_features=genre)

genre_features = dataset.build_item_features(
    [(row.movieId, row.genres) for _, row in real_scored_movies.iterrows()]
)


tfidf = TfidfVectorizer(max_features=500)
all_tags = tfidf.fit_transform(real_scored_movies["tag"])

item_features = sp.hstack([genre_features, all_tags])
item_features = normalize(item_features)

# метрика
def ndcg_at_k(model, interactions, k=10):
    interactions = interactions.tocsr()
    n_users, n_items = interactions.shape
    rec_score = 0
    user_count = 0

    for user_id in range(n_users):
        true_items = interactions.getrow(user_id).indices
        if len(true_items) == 0:
            continue

        scores = model.predict(user_id, np.arange(n_items),
                               item_features=item_features)

        top_k = np.argsort(-scores)[:k]

        good_rec = 0
        for i, item in enumerate(top_k):
            if item in true_items:
                good_rec += 1 / np.log2(i + 2)

        best_rec = sum(1 / np.log2(i + 2)
                        for i in range(min(len(true_items), k)))

        rec_score += good_rec / best_rec if best_rec > 0 else 0
        user_count += 1

    return rec_score / user_count


model = LightFM(loss="warp", no_components=40)

epochs = 10
k = 10

print("Epoch | Precision@10 | NDCG@10")

for epoch in range(epochs):

    model.fit_partial(
        interactions_train,
        sample_weight=weights_train,
        item_features=item_features,
        epochs=1,
        num_threads=2
    )

    prec = precision_at_k(
        model,
        interactions_test,
        item_features=item_features,
        k=k
    ).mean()

    ndcg = ndcg_at_k(model, interactions_test, k=k)

    print(f"{epoch+1:5d} | {prec:.4f} | {ndcg:.4f}")

interactions_per_user = interactions_train.getnnz(axis=1)

print("\nСреднее число взаимодействий на пользователя:",
      np.mean(interactions_per_user))



# коммуникация с пользователем

item_embeddings = model.item_embeddings


def build_vec(liked, disliked):
    vectors = []

    liked_id = [it_id[i] for i in liked if i in it_id]
    disliked_id = [it_id[i] for i in disliked if i in it_id]

    if liked_id:
        vectors.append(item_embeddings[liked_id].mean(axis=0))

    if disliked_id:
        vectors.append(-item_embeddings[disliked_id].mean(axis=0))

    if not vectors:
        return None

    return np.sum(vectors, axis=0)


# если нет данных


def rec_start(seen, n=5):
    pool = mov[~mov["movieId"].isin(seen)].sample(min(200, len(mov)))

    selected = []
    used_genres = set()

    for _, row in pool.iterrows():
        genres = set(row.genres)

        if len(genres & used_genres) < len(genres):
            selected.append(row.movieId)
            used_genres.update(genres)

        if len(selected) == n:
            break

    if len(selected) < n:
        remaining = mov[
            (~mov["movieId"].isin(selected)) &
            (~mov["movieId"].isin(seen))
        ]
        extra = remaining.sample(n - len(selected))["movieId"].tolist()
        selected.extend(extra)

    recs = pd.DataFrame({"movieId": selected})
    recs = recs.merge(mov, on="movieId")

    return recs[["movieId", "title"]]


# начальные рекомендации
def rec_diversity(user_vector, seen, n=5, lambda_div=0.7):
    scores = item_embeddings @ user_vector
    ranked = np.argsort(-scores)

    candidates = []

    for idx in ranked:
        movie_id = inv_item_id_map[idx]

        if movie_id in seen:
            continue

        candidates.append(idx)

        if len(candidates) >= 100:
            break

    selected = []
    selected_idx = []

    for idx in candidates:
        movie_id = inv_item_id_map[idx]

        if not selected:
            selected.append(movie_id)
            selected_idx.append(idx)
            continue

        similarities = [
            np.dot(item_embeddings[idx], item_embeddings[s])
            for s in selected_idx
        ]

        penalty = max(similarities)
        mmr_score = lambda_div * scores[idx] - (1 - lambda_div) * penalty

        selected.append((movie_id, idx, mmr_score))

    first = selected[0]
    rest = [x for x in selected[1:] if isinstance(x, tuple)]

    rest = sorted(rest, key=lambda x: -x[2])

    final = [first]
    final_idx = [selected_idx[0]]

    for movie_id, idx, _ in rest:
        if movie_id not in final:
            final.append(movie_id)
            final_idx.append(idx)

        if len(final) == n:
            break

    recs = pd.DataFrame({"movieId": final})
    recs = recs.merge(mov, on="movieId")

    return recs[["movieId", "title"]]

def final_rec(liked, disliked, seen, n=5):
    user_vector = build_vec(liked, disliked)

    if user_vector is None:
        print(" Подбираю стартовые фильмы...")
        return rec_start(seen, n)
    else:
        print("Персонализирую рекомендации...")
        return rec_diversity(user_vector, seen, n)
5
def chat(user_session_id: int):

    print(f"\n Пользователь {user_session_id} ")
    print("Оценка: 1–5 | 0 = пропуск | -1 = следующий | -99 = выход\n")

    liked = []
    disliked = []
    seen = set()

    last = final_rec(liked, disliked, seen, 5)

    while True:

        print("\n РЕКОМЕНДАЦИИ ")

        for _, row in last.iterrows():

            print(f"\n{row.movieId} | {row.title}")

            try:
                rate = int(input("Оценка: "))
            except:
                print("Введите число")
                continue

            if rate == -99:
                return "EXIT"

            if rate == -1:
                return "NEW_USER"

            seen.add(row.movieId)

            if rate >= 4:
                liked.append(row.movieId)
            elif rate <= 2:
                disliked.append(row.movieId)

        last = final_rec(liked, disliked, seen, 5)


def running():

    u_id = 1

    while True:

        result = chat(u_id)

        if result == "EXIT":
            print("\n STOP")
            break

        print("\n Новый пользователь\n")
        u_id += 1

running()

