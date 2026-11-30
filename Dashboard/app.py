## NOTE: TO RUN DASHBOARD IN BROWSER, ACTIVATE IT FROM THE TERMINAL (DON'T RUN WITH PYTHON ARROW)
### python -m streamlit run Dashboard\app.py

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def style_table(dataframe):
    return dataframe.style.set_properties(
        **{
            "background-color": "#FFFFFF",
            "color": "#253247",
            "border-color": "#E2E8F0",
        }
    ).set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "#EAF0F7"),
                    ("color", "#253247"),
                    ("font-weight", "bold"),
                ],
            }
        ]
    )


def highlight_missing(row):
    if row["Missing Values"] > 0:
        return ["background-color: #FCE8E6; color: #253247"] * len(row)
    else:
        return ["background-color: #FFFFFF; color: #253247"] * len(row)


# ==================================================
# PAGE SETUP
# ==================================================

st.set_page_config(
    page_title="Screen Time & Sleep",
    page_icon="🌙",
    layout="wide"
)

# ==========================================
# COURSE HEADER
# ==========================================

header_html = (
    '<div style="font-family: Georgia, serif; margin-bottom: 12px;">'

    # First row: Course information
    '<div style="color: #83B9E8; font-size: 13px; font-weight: 600;">'
    'DS 6021 / Introduction to Predictive Modeling'
    '</div>'

    # Second row: University (left) and group members (right)
    '<div style="display: flex; justify-content: space-between; '
    'align-items: baseline; flex-wrap: wrap; gap: 8px; '
    'margin-top: 4px; margin-bottom: 4px;">'

    '<div style="color: #D5DEEA; font-size: 12px;">'
    'University of Virginia · MS in Data Science'
    '</div>'

    '<div style="color: #AEBED2; font-size: 11px; text-align: right;">'
    'Jacob Ellis · Maddie Smith · Jack Brennan · '
    'Anna Phillips · Hannah Dykens'
    '</div>'

    '</div>'

    # Divider directly below
    '<div style="border-bottom: 1px solid #425470;"></div>'

    '</div>'
)

st.markdown(header_html, unsafe_allow_html=True)

st.title("🌙 Screen Time & Sleep")

st.write(
    "Exploring relationships between digital habits "
    "and sleep outcomes using synthetic data."
)


# ==================================================
# LOAD DATA
# ==================================================

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "01_Kaggle_Cleaning_EDA"
    / "sleep_doomscrolling_habits.csv"
)


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = load_data(DATA_PATH)


# ==================================================
# CREATE TABS
# ==================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Dataset Overview and EDA",
        "Model 1: Linear Regression",
        "Model 2: Logistic Regression",
        "Model 3: KNN",
        "Model 4: Hierarchical Clustering",
        "Conclusions",
    ]
)



# ==================================================
# TAB 1: DATASET OVERVIEW AND EDA
# ==================================================

with tab1:

    st.header("Dataset Overview")


    st.write(
        "This [Kaggle dataset](https://www.kaggle.com/datasets/harpartapsingh13/sleep-and-doomscrolling-habits-dataset/data) contains synthetic observations related "
        "to screen-time habits, doomscrolling, and sleep patterns."
    )

    # ==========================================
    # DATASET OVERVIEW
    # ==========================================

    # ==========================================
    # SUMMARY METRICS — SINGLE WHITE BOX
    # ==========================================

    metrics_html = (
        '<div style="background-color: #F1F5F9; color: #101D35; '
        'padding: 10px; border-radius: 10px; '
        'display: flex; justify-content: space-around; '
        'align-items: center; margin-bottom: 20px;">'

        '<div style="text-align: center;">'
        '<div style="font-size: 14px; color: #253247;">Total Observations</div>'
        f'<div style="font-size: 32px; font-weight: bold;">{len(df):,}</div>'
        '</div>'

        '<div style="text-align: center;">'
        '<div style="font-size: 14px; color: #253247;">Total Variables</div>'
        f'<div style="font-size: 32px; font-weight: bold;">{len(df.columns):,}</div>'
        '</div>'

        '<div style="text-align: center;">'
        '<div style="font-size: 14px; color: #253247;">Total Missing Values</div>'
        f'<div style="font-size: 32px; font-weight: bold;">{df.isna().sum().sum():,}</div>'
        '</div>'

        '</div>'
    )

    st.markdown(metrics_html, unsafe_allow_html=True)


    # ==========================================
    # KEY VARIABLES
    # ==========================================
    
    num_col, cat_col = st.columns(2, gap="large")

    with num_col:

        st.markdown("#### Key Numerical Variables")

        st.markdown("""
        - **Bedtime Screen Time:** `bedtime_screen_time_minutes`
        - **Sleep Duration:** `sleep_hours_per_night`
        - **Sleep Latency:** `sleep_latency_minutes`
        - **Sleep Quality Score:** `sleep_quality_score`
        """)

    with cat_col:

        st.markdown("#### Key Categorical Variables")

        st.markdown("""
        - **Doomscroller Status:** `doomscroller`
        - **Sleep Quality Category:** `sleep_quality_category`
        """)
    # ==========================================
    # DATASET PREVIEW & MISSING VALUES
    # ==========================================

    preview_col, missing_col = st.columns(2, gap="medium")

    # ------------------------------------------
    # LEFT: DATASET PREVIEW
    # ------------------------------------------


    with preview_col:

        st.markdown("#### Dataset Preview")

        st.dataframe(
            style_table(df.head(10)),
            width="stretch",
            height=300,
            hide_index=True
        )

    # ------------------------------------------
    # RIGHT: MISSING VALUES
    # ------------------------------------------

    with missing_col:

        st.markdown("#### Missing Values by Variable")

        missing = pd.DataFrame({
            "Variable": df.columns,
            "Missing Values": df.isna().sum().values,
            "Percent Missing": (
                df.isna().mean().values * 100
            ).round(2)
        })

        # Sort from most to least missing
        missing = missing.sort_values(
            "Missing Values",
            ascending=False
        )

        # Highlight rows with missing values
        styled_missing = missing.style.apply(
            highlight_missing,
            axis=1
        )

        st.dataframe(
            styled_missing,
            width="stretch",
            height=300,
            hide_index=True,
            column_config={
                "Percent Missing": st.column_config.NumberColumn(
                    "Percent Missing",
                    format="%.2f%%"
                )
            }
        )

    st.info(
        "**Preprocessing Note**: Missing numerical values were imputed using "
        "the median of each variable. Median imputation was selected "
        "to reduce the influence of extreme values and skewed distributions."
    )


    # ==========================================
    # EXPLORATORY DATA ANALYSIS
    # ==========================================

    st.divider()
    st.header("Exploratory Data Analysis")

    st.write(
        "Explore relationships between screen-time habits "
        "and sleep outcomes using the visualizations below."
    )

    # Prepare data
    numeric_vars = df.select_dtypes(
        include="number"
    ).columns.drop(
        "respondent_id",
        errors="ignore"
    ).tolist()

    plot_df = df.copy()

    plot_df["doomscroller"] = (
        plot_df["doomscroller"].astype(str)
    )

    group_colors = {
        "Yes": "#4477AA",
        "No": "#EE8866"
    }

    # ==========================================
    # TOP ROW
    # ==========================================

    top_left, top_right = st.columns(2, gap="medium")

    # ------------------------------------------
    # TOP LEFT: SCATTERPLOT
    # ------------------------------------------

    with top_left:

        st.markdown("#### Screen Time vs. Sleep Outcomes")

        scatter_options = {
            "Screen Time vs. Sleep Duration":
                "sleep_hours_per_night",
            "Screen Time vs. Sleep Latency":
                "sleep_latency_minutes"
        }

        selected_scatter = st.selectbox(
            "Choose a Relationship",
            list(scatter_options.keys())
        )

        y_var = scatter_options[selected_scatter]

        fig_scatter = px.scatter(
            plot_df,
            x="bedtime_screen_time_minutes",
            y=y_var,
            color="doomscroller",
            color_discrete_map=group_colors,
            opacity=0.4,
            trendline="ols",
            title=selected_scatter,
            labels={
                "bedtime_screen_time_minutes":
                    "Bedtime Screen Time (minutes)",
                "sleep_hours_per_night":
                    "Sleep Duration (hours)",
                "sleep_latency_minutes":
                    "Sleep Latency (minutes)",
                "doomscroller": "Doomscroller"
            }
        )

        fig_scatter.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=400,
            autosize=False,
            margin=dict(l=40, r=20, t=60, b=40)
        )

        st.plotly_chart(
            fig_scatter,
            width="stretch",
            theme=None
        )

    # ------------------------------------------
    # TOP RIGHT: VARIABLE DISTRIBUTIONS
    # ------------------------------------------

    with top_right:

        st.subheader("Variable Distributions")

        distribution_options = {
            "Bedtime Screen Time": "bedtime_screen_time_minutes",
            "Sleep Duration": "sleep_hours_per_night",
            "Sleep Latency": "sleep_latency_minutes",
            "Sleep Quality Score": "sleep_quality_score",
            "Doomscroller Status": "doomscroller",
            "Sleep Quality Category": "sleep_quality_category"
        }

        selected_distribution = st.selectbox(
            "Choose a Variable",
            list(distribution_options.keys())
        )

        selected_var = distribution_options[selected_distribution]

        # Categorical variables
        if selected_var in ["doomscroller", "sleep_quality_category"]:

            fig_hist = px.histogram(
                df,
                x=selected_var,
                title=f"Distribution of {selected_distribution}",
                labels={
                    selected_var: selected_distribution
                }
            )

        # Numerical variables
        else:

            fig_hist = px.histogram(
                df,
                x=selected_var,
                nbins=30,
                title=f"Distribution of {selected_distribution}",
                labels={
                    selected_var: selected_distribution
                }
            )

        fig_hist.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=400,
            autosize=False,
            margin=dict(l=40, r=20, t=60, b=40),
            yaxis_title="Number of Respondents"
        )

        st.plotly_chart(
            fig_hist,
            width="stretch",
            theme=None
        )

    # ==========================================
    # BOTTOM ROW
    # ==========================================

    bottom_left, bottom_right = st.columns(
        2,
        gap="medium"
    )

    # ------------------------------------------
    # BOTTOM LEFT: CORRELATION HEATMAP
    # ------------------------------------------

    with bottom_left:

        st.subheader("Correlation Heatmap")

        show_top8 = st.toggle(
            "Show Top 10 Correlated Variables",
            value=False
        )

        # Calculate correlations using all numeric variables
        corr = df[numeric_vars].corr()

        if show_top8:

            # Find the 10 variables most strongly correlated
            # with sleep_quality_score (excluding itself)
            top10 = (
                corr["sleep_quality_score"]
                .drop("sleep_quality_score")
                .abs()
                .sort_values(ascending=False)
                .head(10)
                .index
                .tolist()
            )

            # Include sleep quality score as the reference variable
            selected_vars = ["sleep_quality_score"] + top10

            # Create smaller correlation matrix
            corr_display = corr.loc[selected_vars, selected_vars]

            heatmap_title = "Top 10 Correlates of Sleep Quality"

        else:

            corr_display = corr
            heatmap_title = "Correlation Heatmap: All Variables"

        fig_corr = px.imshow(
            corr_display,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=heatmap_title
        )

        fig_corr.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=500,
            margin=dict(l=40, r=20, t=60, b=40),
            xaxis=dict(tickfont=dict(size=9)),
            yaxis=dict(tickfont=dict(size=9))
        )

        st.plotly_chart(
            fig_corr,
            width="stretch",
            theme=None
        )

    # ------------------------------------------
    # BOTTOM RIGHT: KDE PLOT
    # ------------------------------------------

    with bottom_right:

        st.markdown("#### Sleep Outcomes by Doomscroller Status")

        kde_options = {
            "Sleep Latency": "sleep_latency_minutes",
            "Sleep Duration (Hours)": "sleep_hours_per_night"
        }

        selected_kde = st.selectbox(
            "Choose a Sleep Outcome",
            list(kde_options.keys())
        )

        kde_var = kde_options[selected_kde]

        import numpy as np
        import plotly.graph_objects as go
        from scipy.stats import gaussian_kde

        fig_kde = go.Figure()

        for group, subset in plot_df.groupby("doomscroller"):

            values = (
                subset[kde_var]
                .dropna()
                .to_numpy()
            )

            if len(values) < 2 or np.std(values) == 0:
                continue

            kde = gaussian_kde(values)

            grid = np.linspace(
                values.min(),
                values.max(),
                200
            )

            fig_kde.add_trace(
                go.Scatter(
                    x=grid,
                    y=kde(grid),
                    mode="lines",
                    name=str(group),
                    line=dict(
                        color=group_colors.get(
                            str(group), "#64748B"
                        ),
                        width=3
                    )
                )
            )

        fig_kde.update_layout(
            title=f"{selected_kde} by Doomscroller Status",
            xaxis_title=selected_kde,
            yaxis_title="Estimated Density",
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=500,
            margin=dict(l=40, r=20, t=60, b=40),
            legend_title="Doomscroller"
        )

        st.plotly_chart(
            fig_kde,
            width="stretch",
            theme=None
        )



# ==================================================
# TAB 2: LINEAR REGRESSION
# ==================================================

with tab2:

    st.header("Model 1: Linear Regression")

    st.write(
        "Linear regression model results will go here."
    )


# ==================================================
# TAB 3: LOGISTIC REGRESSION
# ==================================================

with tab3:

    st.header("Model 2: Logistic Regression")

    st.write(
        "Interactive regularization and threshold "
        "analysis will go here."
    )


# ==================================================
# TAB 4: KNN
# ==================================================

with tab4:

    st.header("Model 3: K-Nearest Neighbors")

    st.write(
        "KNN model results will go here."
    )


# ==================================================
# TAB 5: HIERARCHICAL CLUSTERING
# ==================================================

with tab5:

    st.header("Model 4: Hierarchical Clustering")

    st.write(
        "Hierarchical clustering results will go here."
    )


# ==================================================
# TAB 6: CONCLUSIONS AND AB-TESTING
# ==================================================

with tab6:

    st.header("Conclusions and A/B Testing")

    st.write(
        "Overall findings and A/B testing analysis "
        "will go here."
    )