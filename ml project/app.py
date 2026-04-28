import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Page config
st.set_page_config(page_title="Tourist Recommender", page_icon="🌍")

# Title
st.title("🌍 Tourist Place Recommendation System")
st.write("Find the best places based on your preferences ✈️")

# Load dataset
data = pd.read_csv("tourism.csv")

# Encode categorical values
le_season = LabelEncoder()
le_interest = LabelEncoder()

data['Season'] = le_season.fit_transform(data['Season'])
data['Interest'] = le_interest.fit_transform(data['Interest'])

# Features & Target
X = data[['Budget', 'Season', 'Interest']]
y = data['Place']

# Train Models
dt = DecisionTreeClassifier().fit(X, y)
knn = KNeighborsClassifier(n_neighbors=5).fit(X, y)
nb = GaussianNB().fit(X, y)

# Sidebar Inputs
st.sidebar.header("🧾 Enter Your Preferences")

budget = st.sidebar.slider("💰 Budget", 1000, 10000, 4000)

season = st.sidebar.selectbox(
    "🌦️ Season",
    ["Summer", "Winter", "All"]
)

interest = st.sidebar.selectbox(
    "🎯 Interest",
    ["Nature", "Beach", "City", "Spiritual"]
)

# Encode input
season_enc = le_season.transform([season])[0]
interest_enc = le_interest.transform([interest])[0]

user_input = [[budget, season_enc, interest_enc]]

# Button
if st.button("🔍 Recommend Places"):
    dt_pred = dt.predict(user_input)[0]
    knn_pred = knn.predict(user_input)[0]
    nb_pred = nb.predict(user_input)[0]

    st.subheader("✨ Recommended Places")

    col1, col2, col3 = st.columns(3)

    col1.metric("🌳 Decision Tree", dt_pred)
    col2.metric("👥 KNN", knn_pred)
    col3.metric("📊 Naïve Bayes", nb_pred)

    st.success("🎉 Happy Journey!")

    # Show dataset (optional)
    with st.expander("📊 View Dataset"):
        st.dataframe(data)