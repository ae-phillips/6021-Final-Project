## NOTE: TO RUN DASHBOARD IN BROWSER, ACTIVATE IT FROM THE TERMINAL (DON'T RUN WITH PYTHON ARROW)
### python -m streamlit run Dashboard\app.py


from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def style_table(dataframe):
    return (
        dataframe.style
        .set_properties(**{
            "background-color": "#FFFFFF",
            "color": "#253247",
            "border-color": "#E2E8F0"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#EAF0F7"),
                    ("color", "#253247"),
                    ("font-weight", "bold")
                ]
            }
        ])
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

st.title("🌙 Screen Time & Sleep")

st.write(
    "Exploring relationships between digital habits "
    "and sleep outcomes using synthetic data."
)


# ==================================================
# LOAD DATA
# ==================================================

DATA_PATH = Path(__file__).resolve().parent.parent / "01_Kaggle_Cleaning_EDA" / "sleep_doomscrolling_habits.csv"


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

tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset Overview",
    "Cleaning & Preprocessing",
    "Interactive EDA",
    "Key Findings"
])


# ==================================================
# TAB 1: DATASET OVERVIEW
# ==================================================

with tab1:

    st.header("Dataset Overview")

    st.write(
        "This dataset contains synthetic observations "
        "related to screen-time habits, doomscrolling, "
        "and sleep patterns."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Observations", f"{len(df):,}")
    col2.metric("Variables", len(df.columns))
    col3.metric(
        "Missing Values",
        f"{df.isna().sum().sum():,}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        style_table(df.head(20)),
        width="stretch",
        hide_index=True
    )


# ==================================================
# TAB 2: CLEANING & PREPROCESSING
# ==================================================

with tab2:

    st.header("Cleaning & Preprocessing")

    st.write(
        "This section summarizes the initial data quality "
        "checks and will document the preprocessing steps "
        "used in our analysis."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Missing Values",
        f"{df.isna().sum().sum():,}"
    )

    col2.metric(
        "Duplicate Rows",
        f"{df.duplicated().sum():,}"
    )

    st.subheader("Missing Values by Variable")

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
        hide_index=True,
        column_config={
            "Percent Missing": st.column_config.NumberColumn(
                "Percent Missing",
                format="%.2f%%"
            )
        }
    )

    st.subheader("Preprocessing Decisions")

    st.info(
        "We'll add descriptions of your actual cleaning, "
        "feature selection, encoding, and scaling "
        "decisions here."
    )


# ==================================================
# TAB 3: INTERACTIVE EDA
# ==================================================

with tab3:

    st.header("Interactive Data Exploration")

    st.write(
        "Choose variables to explore relationships "
        "between screen-time habits and sleep outcomes."
    )

    # ----------------------------------------------
    # SCATTERPLOT
    # ----------------------------------------------

    st.subheader("Screen Time vs. Sleep Outcomes")

    screen_vars = [
        "bedtime_screen_time_minutes",
        "total_daily_screen_time_hours",
        "doomscroll_sessions_per_night",
        "avg_doomscroll_session_minutes",
        "phone_checks_per_night",
        "number_of_news_apps_used"
    ]

    sleep_vars = [
        "sleep_hours_per_night",
        "sleep_latency_minutes",
        "sleep_quality_score",
        "daytime_fatigue_score",
        "number_of_night_wakeups",
        "weekly_sleep_debt_hours"
    ]

    screen_vars = [
        v for v in screen_vars
        if v in df.columns
    ]

    sleep_vars = [
        v for v in sleep_vars
        if v in df.columns
    ]

    if screen_vars and sleep_vars:

        col1, col2 = st.columns(2)

        with col1:
            x_var = st.selectbox(
                "Screen-Time Variable",
                screen_vars
            )

        with col2:
            y_var = st.selectbox(
                "Sleep Outcome",
                sleep_vars
            )

        plot_df = df.copy()

        if "doomscroller" in plot_df.columns:
            plot_df["doomscroller"] = (
                plot_df["doomscroller"].astype(str)
            )
            color_var = "doomscroller"
        else:
            color_var = None

        fig = px.scatter(
            plot_df,
            x=x_var,
            y=y_var,
            color=color_var,
            opacity=0.4,
            title=f"{x_var} vs. {y_var}"
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=500
        )

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None
        )

    else:
        st.warning(
            "Expected screen-time or sleep variables "
            "were not found in the dataset."
        )

    # ----------------------------------------------
    # HISTOGRAM
    # ----------------------------------------------

    st.divider()
    st.subheader("Variable Distributions")

    numeric_vars = df.select_dtypes(
        include="number"
    ).columns.tolist()

    numeric_vars = [
        v for v in numeric_vars
        if v != "respondent_id"
    ]

    if numeric_vars:

        selected_var = st.selectbox(
            "Choose a Numeric Variable",
            numeric_vars
        )

        fig_hist = px.histogram(
            df,
            x=selected_var,
            nbins=30,
            title=f"Distribution of {selected_var}"
        )

        fig_hist.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=450
        )

        st.plotly_chart(
            fig_hist,
            width="stretch",
            theme=None
        )

    # ----------------------------------------------
    # CORRELATION HEATMAP
    # ----------------------------------------------

    st.divider()
    st.subheader("Correlation Heatmap")

    st.write(
        "Pearson correlations between numeric variables "
        "in the dataset."
    )

    if len(numeric_vars) >= 2:

        corr = df[numeric_vars].corr()

        fig_corr = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Correlation Heatmap"
        )

        fig_corr.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#253247",
            height=700
        )

        st.plotly_chart(
            fig_corr,
            width="stretch",
            theme=None
        )


# ==================================================
# TAB 4: KEY FINDINGS
# ==================================================

with tab4:

    st.header("Key Findings")

    st.write(
        "We'll use this section to summarize the most "
        "important patterns from our exploratory analysis "
        "and explain how they informed our model choices."
    )

    st.subheader("Main Observations")

    st.info(
        "Add findings here after reviewing your "
        "EDA results."
    )

    st.subheader("Limitations")

    st.warning(
        "The dataset is synthetic. Observed relationships "
        "should not be interpreted as causal effects "
        "or assumed to generalize to real-world populations."
    )
