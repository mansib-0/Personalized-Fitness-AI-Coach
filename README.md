# Personalized Fitness AI Coach

A smart web application that generates personalized workout routines by clustering user physiological profiles and goals.

## Features
- **Unsupervised Learning:** Uses `scikit-learn`'s K-Means clustering algorithm to group users into archetype clusters based on Age, Weight, Activity Level, and Goals.
- **Dynamic Recommendations:** Serves specific workout routines and macro-nutritional advice tailored to the cluster the user falls into.
- **Interactive UI:** Built using `Streamlit` for a clean, form-based web dashboard.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mansib-0/Personalized-Fitness-AI-Coach.git
cd Personalized-Fitness-AI-Coach
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Start the web dashboard:
```bash
streamlit run app.py
```
