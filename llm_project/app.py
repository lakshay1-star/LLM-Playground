"""A tiny Streamlit demo app to interact with the DummyLLM."""
import streamlit as st
from .model import DummyLLM

st.title('LLM Project Demo (Lakshay)')
model = DummyLLM()

prompt = st.text_area('Enter prompt', 'What is the sentiment of this sentence? I love this.')
if st.button('Generate'):
    out = model.generate(prompt)
    st.write('**Model output:**', out)
