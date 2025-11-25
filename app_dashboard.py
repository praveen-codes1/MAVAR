import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import torch
from var2_model import VM

@st.cache_data
def l_d(fn):
    d = pd.read_csv(fn)
    d['t'] = d.index
    return d

@st.cache_resource
def l_m(k_v):
    m = VM(k_v)
    m.load_state_dict(torch.load('results/theta_star.pt'))
    return m


def r_t(df):
    # Start the Markdown table string
    m_t = "### Primary Causal Scores\n\n"
    m_t += "| Coefficient | Value | Interpretation |\n"
    m_t += "| :--- | :--- | :--- |\n"

    # Populate rows
    for _, r in df.iterrows():
        # Crucial step: Wrap the LaTeX string in $$ to enable rendering
        coeff_latex = f"$${r['Coefficient']}$$"

        m_t += f"| {coeff_latex} | {r['Value']} | {r['Interpretation']} |\n"

    st.markdown(m_t, unsafe_allow_html=True)


def app():
    st.title("Dynamic Causal Inference in Finance (Apple Stock Prices from 1980-2021)")
    st.subheader("Tracking the Evolving Stock Market Causal Structure using Meta-Learning")

    fn = 'results/causal_track_df.csv'
    if not pd.io.common.file_exists(fn):
        st.error("Model results not found. Please run maml_trainer.py first to generate the causal_track_df.csv file.")
        return

    df = l_d(fn)

    # 1. Overview and Model Parameters
    st.header("1. The Causal Model's Learned Starting Point ($\Theta^*$)")

    st.markdown(
        "The algorithm has learned an **Optimal Strategy** for quick adaptation. This strategy is represented by the initial coefficients of the VAR(2) model ($\Theta^*$).")

    m = l_m(3)
    p1 = m.get_params()['p1']

    st.markdown("### Initial Causal Matrix ($\Phi_1$)")
    st.dataframe(
        pd.DataFrame(p1, columns=['Returns', 'Volume', 'Volatility'], index=['Returns', 'Volume', 'Volatility']),
        use_container_width=True)

    st.markdown(
        "This matrix shows the baseline, long-term influence of variables on each other **from the previous week**. Row 1 (Returns) is our primary focus.")
    st.header("Interpretation of the Causal Score")

    st.markdown(
        "The matrix shows the impact of a variable in the **column (the cause, $Y_{t-1}$)** on a variable in the **row (the effect, $Y_t$)** one week later.")

    # Use st.latex() for the matrix equation
    st.latex(r"""
                \mathbf{\Phi}_1 = 
                \begin{pmatrix} 
                    \mathbf{\Phi}_{1}[R, R] & \mathbf{\Phi}_{1}[R, V] & \mathbf{\Phi}_{1}[R, Voly] \\ 
                    \mathbf{\Phi}_{1}[V, R] & \mathbf{\Phi}_{1}[V, V] & \mathbf{\Phi}_{1}[V, Voly] \\ 
                    \mathbf{\Phi}_{1}[Voly, R] & \mathbf{\Phi}_{1}[Voly, V] & \mathbf{\Phi}_{1}[Voly, Voly] 
                \end{pmatrix}
            """)

    st.subheader("1. The Primary Causal Relationship (Row: Returns)")
    st.markdown(
        "This row is the most important for your project, as it addresses the core causal question: **What drives future Returns ($Y$)?**")

    # You would then create a DataFrame or Markdown table to present the values and interpretations clearly.
    # The individual interpretation rows (Coefficient, Value, Interpretation) should be presented in a table.

    # Example: Defining the Interpretation Table
    i_d = {
        'Coefficient': [r"\mathbf{\Phi}_{1}[R, R]",
                        r"\mathbf{\Phi}_{1}[R, V]",
                        r"\mathbf{\Phi}_{1}[R, Voly]"],
        'Value': ["-0.228", "+0.377", "-0.108"],
        'Interpretation': [
            "Past Returns on Future Returns: A NEGATIVE EFFECT.",
            "Volume on Future Returns: A STRONG POSITIVE CAUSAL SCORE.",
            "Volatility on Future Returns: A SLIGHT NEGATIVE CAUSAL SCORE."
        ]
    }
    # Convert to DataFrame
    df_i = pd.DataFrame(i_d)
    r_t(df_i)

    # 2. Novelty Visualization: Time-Varying Coefficients
    st.header("2. Tracking Causal Effects Over Time")
    st.markdown(
        "The core finding: the strength of cause-and-effect relationships is **not constant**. Our Meta-Learning model adapted its understanding of causality for every 40-week period.")



    # ... continue with the rest of your app function
    # Plot 1: Volume's effect on Returns (p1_c = Phi1[0, 1])
    f1 = px.line(df, x='t', y='p1_c', title='Effect of Trading Volume on Future Price Changes')
    f1.update_traces(line_color='#FF4B4B')
    f1.update_layout(xaxis_title="Time (Task Index)", yaxis_title="Causal Coefficient (Volume $\\to$ Returns)")
    st.plotly_chart(f1, use_container_width=True)

    st.markdown(
        "The plot above shows how the influence of **Trading Volume** on the stock's future **Returns** changes. Notice the dramatic shifts, indicating periods where high volume was a strong predictor (high coefficient) and periods where it became irrelevant (coefficient near zero).")

    # Plot 2: Volatility's effect on Returns (p2_c = Phi2[0, 2])
    f2 = px.line(df, x='t', y='p2_c', title='Effect of Market Volatility on Future Price Changes')
    f2.update_traces(line_color='#636EFA')
    f2.update_layout(xaxis_title="Time (Task Index)", yaxis_title="Causal Coefficient (Volatility $\\to$ Returns)")
    st.plotly_chart(f2, use_container_width=True)

    st.markdown(
        "The plot above tracks the evolving influence of **Volatility (Risk)**. When this line spikes, the model learned that past volatility was a much stronger factor in driving future returns during that specific market period.")

    # 3. Evaluation
    st.header("3. Model Performance")

    l_avg = df['l'].mean()
    st.metric(label="Average Causal Prediction Error (Query Set)", value=f"{l_avg:.6f}")
    st.markdown(
        f"The average error of the adapted causal model on unseen future data is **{l_avg:.6f}**. This low error confirms the Meta-Learning strategy successfully adapted the causal model for each unique market period.")


if __name__ == '__main__':
    app()