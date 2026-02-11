import streamlit as st
import pandas as pd
import numpy as np
import math

# -------------------- ENTROPY --------------------
def entropy(col):
    values, counts = np.unique(col, return_counts=True)
    return -sum((counts[i] / len(col)) * math.log2(counts[i] / len(col)) 
                for i in range(len(values)))

# -------------------- INFORMATION GAIN --------------------
def info_gain(df, attr, target):
    total_entropy = entropy(df[target])
    vals = df[attr].unique()
    
    weighted_entropy = sum(
        (len(df[df[attr] == v]) / len(df)) *
        entropy(df[df[attr] == v][target])
        for v in vals
    )
    
    return total_entropy - weighted_entropy

# -------------------- ID3 ALGORITHM --------------------
def id3(df, target, attrs):
    
    # If all target values same
    if len(df[target].unique()) == 1:
        return df[target].iloc[0]
    
    # If no attributes left
    if not attrs:
        return df[target].mode()[0]
    
    # Select best attribute
    best = max(attrs, key=lambda a: info_gain(df, a, target))
    tree = {best: {}}
    
    for val in df[best].unique():
        sub_df = df[df[best] == val]
        remaining_attrs = [a for a in attrs if a != best]
        tree[best][val] = id3(sub_df, target, remaining_attrs)
    
    return tree

# -------------------- PREDICTION --------------------
def predict(tree, input_data):
    
    # If leaf node
    if not isinstance(tree, dict):
        return tree
    
    root = next(iter(tree))
    val = input_data.get(root)
    
    if val in tree[root]:
        return predict(tree[root][val], input_data)
    else:
        return "Unknown"

# -------------------- STREAMLIT UI --------------------
st.title("ID3 Decision Tree Classifier")

# Default Dataset (Play Tennis)
data_dict = {
    "outlook": ['sunny','sunny','overcast','rain','rain','overcast',
                'sunny','sunny','overcast','rain','overcast','overcast','rain','sunny'],
    
    "humidity": ['high','normal','high','normal','high','high',
                 'normal','normal','normal','high','high','normal','normal','high'],
    
    "playtennis": ['no','yes','yes','yes','no','yes',
                   'yes','yes','yes','no','yes','yes','yes','no']
}

df = pd.DataFrame(data_dict)

# CSV Upload
uploaded_file = st.file_uploader("Upload CSV", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)

st.write("Dataset Preview:")
st.dataframe(df)

# Select Target Column
target_col = st.selectbox("Select Target Column", df.columns, index=len(df.columns)-1)

# Feature Columns
features = [col for col in df.columns if col != target_col]

# Train Button
if st.button("Train Model"):
    tree = id3(df, target_col, features)
    st.session_state["tree"] = tree
    st.success("Model Trained Successfully!")
    st.json(tree)

# Prediction Section
if "tree" in st.session_state:
    st.subheader("Make Prediction")
    
    inputs = {}
    for col in features:
        inputs[col] = st.selectbox(col, df[col].unique())
    
    if st.button("Predict"):
        result = predict(st.session_state["tree"], inputs)
        st.write(f"### Result: {result}")
