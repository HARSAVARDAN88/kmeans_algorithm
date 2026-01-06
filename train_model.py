import pandas as pd
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# load dataset
df = pd.read_csv("customer_kmeans.csv")

# scale data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# train model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(scaled_data)

# save model
pickle.dump(kmeans, open("kmeans_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model saved successfully")
