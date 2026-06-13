import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Personalized Fitness AI Coach", page_icon="🏋️‍♂️")

st.title("🏋️‍♂️ Personalized Fitness AI Coach")
st.write("Enter your biometric data and fitness goals to receive a personalized, AI-generated workout plan based on user clustering.")

@st.cache_resource
def build_fitness_clusters():
    # Synthetic data representing various user fitness profiles
    # Features: Age, Weight(kg), Activity Level (1-10), Goal (1: Loss, 2: Maintenance, 3: Muscle Gain)
    np.random.seed(42)
    n_samples = 500
    
    age = np.random.randint(18, 60, n_samples)
    weight = np.random.normal(75, 15, n_samples)
    activity = np.random.randint(1, 11, n_samples)
    goal = np.random.choice([1, 2, 3], n_samples)
    
    df = pd.DataFrame({'Age': age, 'Weight': weight, 'Activity': activity, 'Goal': goal})
    
    scaler = StandardScaler()
    scaled_df = scaler.fit_transform(df)
    
    # K-Means Clustering to group similar user profiles
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(scaled_df)
    
    return kmeans, scaler

with st.spinner("Loading AI Clustering Engine..."):
    kmeans_model, scaler = build_fitness_clusters()

# Workout plan database mapped roughly to the 5 clusters
workout_plans = {
    0: "Beginner Fat Loss: 3 days of light cardio (30 mins walking) + 2 days of bodyweight circuits.",
    1: "Advanced Hypertrophy: 5-day heavy weightlifting split (Push/Pull/Legs/Upper/Lower).",
    2: "Active Maintenance: 3 days of mixed resistance training + 2 days of HIIT or sports.",
    3: "Senior/Low-Impact: Water aerobics, yoga, and light resistance band training 4 days a week.",
    4: "Moderate Recomp: 4 days of full-body weightlifting + 20 mins of post-workout cardio."
}

st.sidebar.header("Your Profile")
u_age = st.sidebar.number_input("Age", 18, 100, 25)
u_weight = st.sidebar.number_input("Weight (kg)", 40.0, 150.0, 70.0)
u_activity = st.sidebar.slider("Current Activity Level (1=Sedentary, 10=Athlete)", 1, 10, 5)

goal_map = {"Fat Loss": 1, "Maintenance": 2, "Muscle Gain": 3}
u_goal_str = st.sidebar.selectbox("Primary Goal", list(goal_map.keys()))
u_goal = goal_map[u_goal_str]

if st.button("Generate My AI Workout Plan"):
    with st.spinner("Analyzing your profile and finding similar athletes..."):
        # Predict Cluster
        input_data = pd.DataFrame({'Age': [u_age], 'Weight': [u_weight], 'Activity': [u_activity], 'Goal': [u_goal]})
        scaled_input = scaler.transform(input_data)
        
        cluster_id = kmeans_model.predict(scaled_input)[0]
        
        st.markdown("---")
        st.success("Plan Generated Successfully!")
        st.subheader("Your AI-Assigned Cluster")
        st.write(f"You have been grouped with **Cluster #{cluster_id}**, representing users with similar physiological profiles and objectives.")
        
        st.subheader("Recommended Weekly Plan")
        st.info(workout_plans.get(cluster_id, "Standard 3-day full body routine."))
        
        st.subheader("Nutrition Tip")
        if u_goal == 1:
            st.write("Maintain a slight caloric deficit (300-500 kcals) while keeping protein intake high.")
        elif u_goal == 3:
            st.write("Maintain a caloric surplus with roughly 1.6-2.2g of protein per kg of bodyweight.")
        else:
            st.write("Focus on eating at maintenance calories with a balanced macronutrient split.")

st.markdown("---")
st.markdown("*Built using Scikit-Learn K-Means Clustering & Streamlit.*")
