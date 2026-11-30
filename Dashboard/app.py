## NOTE: TO RUN DASHBOARD IN BROWSER, ACTIVATE IT FROM THE TERMINAL (DON'T RUN WITH PYTHON ARROW)
### python -m streamlit run Dashboard\app.py

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import models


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

# Cleaned data used by the model notebooks (and the model tabs)
CLEAN_PATH = (
    Path(__file__).resolve().parent.parent
    / "01_Kaggle_Cleaning_EDA"
    / "sleep_clean.csv"
)


# Models train once, then Streamlit reuses the results
@st.cache_resource(show_spinner=False)
def get_knn_results(path):
    return models.run_knn(pd.read_csv(path))


@st.cache_resource(show_spinner=False)
def get_clustering_results(path):
    return models.run_clustering(pd.read_csv(path))


# Shared look for the model tab charts
CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font_color="#253247",
    margin=dict(l=40, r=20, t=60, b=40),
)

QUALITY_COLORS = {"Poor": "#CC6677", "Fair": "#DDCC77", "Good": "#44AA99"}

# Cluster 2 is the doomscrolling group, so it gets the same
# blue as doomscrollers in the EDA tab
CLUSTER_COLORS = {1: "#EE8866", 2: "#4477AA"}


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
        "Can we predict whether someone's sleep quality is "
        "**Poor, Fair, or Good** from their screen time, "
        "doomscrolling, lifestyle and demographics? KNN classifies "
        "each person by looking at the most similar people in the "
        "training data."
    )

    with st.spinner("Training KNN (first load only)..."):
        knn = get_knn_results(CLEAN_PATH)

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Test Accuracy",
        f"{knn['test_accuracy']:.0%}",
        delta=f"{knn['test_accuracy'] - knn['baseline_accuracy']:+.0%} vs. baseline",
        border=True
    )
    m2.metric(
        "Baseline Accuracy",
        f"{knn['baseline_accuracy']:.0%}",
        help="Always guessing the most common category.",
        border=True
    )
    m3.metric(
        "Best k (Neighbors)",
        knn["best_k"],
        help=f"Chosen by 5-fold cross-validation ({knn['best_weights']} weights).",
        border=True
    )
    m4.metric(
        "CV Accuracy",
        f"{knn['cv_accuracy']:.0%}",
        help=f"Average over 5 folds of the {knn['n_train']} training rows.",
        border=True
    )

    # ------------------------------------------
    # ACCURACY VS K  |  CONFUSION MATRIX
    # ------------------------------------------

    knn_left, knn_right = st.columns(2, gap="medium")

    with knn_left:

        st.subheader("Choosing k")

        curve = knn["cv_curve"].copy()
        curve["weights"] = curve["weights"].str.title()

        fig_k = px.line(
            curve,
            x="k",
            y="cv_accuracy",
            color="weights",
            color_discrete_map={"Uniform": "#4477AA", "Distance": "#EE8866"},
            labels={
                "k": "k (number of neighbors)",
                "cv_accuracy": "Cross-Validation Accuracy",
                "weights": "Weights"
            },
            title="Cross-Validated Accuracy vs. k"
        )

        fig_k.add_vline(
            x=knn["best_k"],
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Best k = {knn['best_k']}",
            annotation_position="top left"
        )

        fig_k.update_yaxes(tickformat=".0%")
        fig_k.update_layout(**CHART_LAYOUT, height=420)

        st.plotly_chart(fig_k, width="stretch", theme=None)

    with knn_right:

        st.subheader("Where the Model Gets Confused")

        fig_cm = px.imshow(
            knn["confusion"],
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="People"),
            title=f"Confusion Matrix (Test Set, n = {knn['n_test']})"
        )

        fig_cm.update_layout(**CHART_LAYOUT, height=420)
        fig_cm.update_traces(textfont_size=16)

        st.plotly_chart(fig_cm, width="stretch", theme=None)

    # ------------------------------------------
    # RECALL BY CATEGORY  |  TAKEAWAY
    # ------------------------------------------

    recall_left, recall_right = st.columns([3, 2], gap="medium")

    with recall_left:

        st.subheader("How Often Each Group Is Identified")

        recall = knn["recall"].rename("recall").reset_index()
        recall.columns = ["category", "recall"]

        fig_recall = px.bar(
            recall,
            x="recall",
            y="category",
            orientation="h",
            color="category",
            color_discrete_map=QUALITY_COLORS,
            text=recall["recall"].map("{:.0%}".format),
            labels={"recall": "Recall (share correctly identified)", "category": ""},
            title="Recall by Sleep Quality Category"
        )

        fig_recall.update_xaxes(tickformat=".0%", range=[0, 1])
        fig_recall.update_layout(**CHART_LAYOUT, height=300, showlegend=False)

        st.plotly_chart(fig_recall, width="stretch", theme=None)

    with recall_right:

        st.subheader("Takeaway")

        best_class = knn["recall"].idxmax()
        worst_class = knn["recall"].idxmin()

        st.info(
            f"KNN gets **{knn['test_accuracy']:.0%}** of test cases right, "
            f"compared with **{knn['baseline_accuracy']:.0%}** for guessing. "
            f"It is best at spotting **{best_class}** sleepers "
            f"({knn['recall'][best_class]:.0%}) and struggles with "
            f"**{worst_class}** ({knn['recall'][worst_class]:.0%}), which "
            f"sits between the other two."
        )

        st.caption(
            "Without demographics and region (numeric features only), "
            f"test accuracy is {knn['numeric_only_test_accuracy']:.0%}, "
            "so those columns don't help the predictions."
        )


# ==================================================
# TAB 5: HIERARCHICAL CLUSTERING
# ==================================================

with tab5:

    st.header("Model 4: Hierarchical Clustering")

    st.write(
        "Without telling the model anything about sleep quality, "
        "do people fall into natural groups? Hierarchical clustering "
        "repeatedly merges the most similar people (Gower distance, "
        "complete linkage) into a tree, which we cut into clusters."
    )

    with st.spinner("Building clusters (first load only)..."):
        hc = get_clustering_results(CLEAN_PATH)

    sizes = hc["sizes"]
    profile = hc["profile"]
    cluster_names = {
        c: f"Cluster {c} (n = {sizes[c]})" for c in sizes.index
    }

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    h1, h2, h3, h4 = st.columns(4)

    h1.metric("Clusters", len(sizes), border=True)
    h2.metric("Cluster 1 Size", sizes[1], border=True)
    h3.metric("Cluster 2 Size", sizes[2], border=True)
    h4.metric(
        "Silhouette Score",
        f"{hc['silhouette']:.2f}",
        help=(
            "How cleanly the clusters separate, from -1 to 1. "
            "Values near 0 mean the groups overlap a lot."
        ),
        border=True
    )

    # ------------------------------------------
    # DENDROGRAM  |  SILHOUETTE VS K
    # ------------------------------------------

    tree_left, tree_right = st.columns([3, 2], gap="medium")

    with tree_left:

        st.subheader("The Cluster Tree")

        import plotly.graph_objects as go

        fig_tree = go.Figure()

        for xs, ys in zip(hc["dendro_icoord"], hc["dendro_dcoord"]):
            fig_tree.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color="#4477AA", width=1.5),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

        # Height where the tree splits into 2 clusters
        cut_height = sorted(max(d) for d in hc["dendro_dcoord"])[-2:]
        fig_tree.add_hline(
            y=sum(cut_height) / 2,
            line_dash="dash",
            line_color="#EE8866",
            annotation_text="Cut into 2 clusters",
            annotation_position="top right"
        )

        fig_tree.update_layout(
            **CHART_LAYOUT,
            height=420,
            title="Dendrogram (top 30 branches)",
            xaxis=dict(showticklabels=False, title="People (grouped)"),
            yaxis_title="Gower Dissimilarity"
        )

        st.plotly_chart(fig_tree, width="stretch", theme=None)

    with tree_right:

        st.subheader("Why 2 Clusters?")

        sil = hc["silhouettes"]

        fig_sil = px.line(
            sil,
            x="K",
            y="silhouette",
            markers=True,
            labels={"K": "Number of Clusters", "silhouette": "Average Silhouette"},
            title="Silhouette Score vs. Number of Clusters"
        )
        fig_sil.update_traces(line_color="#4477AA")
        fig_sil.add_vline(x=2, line_dash="dash", line_color="#64748B")
        fig_sil.update_xaxes(dtick=1)
        fig_sil.update_layout(**CHART_LAYOUT, height=420)

        st.plotly_chart(fig_sil, width="stretch", theme=None)

    # ------------------------------------------
    # WHAT SEPARATES THE CLUSTERS  |  SLEEP QUALITY
    # ------------------------------------------

    sep_left, sep_right = st.columns(2, gap="medium")

    with sep_left:

        st.subheader("What Separates the Clusters")

        top_diff = profile["std_diff"].head(10).iloc[::-1].rename("std_diff").reset_index()
        top_diff.columns = ["variable", "std_diff"]
        top_diff["label"] = top_diff["variable"].str.replace("_", " ").str.title()
        top_diff["direction"] = np.where(
            top_diff["std_diff"] > 0, "Higher in Cluster 2", "Higher in Cluster 1"
        )

        fig_sep = px.bar(
            top_diff,
            x="std_diff",
            y="label",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Higher in Cluster 2": CLUSTER_COLORS[2],
                "Higher in Cluster 1": CLUSTER_COLORS[1]
            },
            labels={
                "std_diff": "Difference (standard deviations)",
                "label": "",
                "direction": ""
            },
            title="Top 10 Differences Between Clusters"
        )

        # Keep bars sorted by size (largest at top), not grouped by color
        fig_sep.update_yaxes(
            categoryorder="array",
            categoryarray=top_diff["label"].tolist()
        )

        fig_sep.update_layout(
            **CHART_LAYOUT,
            height=460,
            legend=dict(orientation="h", y=-0.2)
        )

        st.plotly_chart(fig_sep, width="stretch", theme=None)

    with sep_right:

        st.subheader("Sleep Quality by Cluster")

        quality = (
            hc["quality_by_cluster"]
            .rename(index=cluster_names)
            .reset_index()
            .melt(id_vars="cluster", var_name="category", value_name="share")
        )

        fig_quality = px.bar(
            quality,
            x="cluster",
            y="share",
            color="category",
            color_discrete_map=QUALITY_COLORS,
            category_orders={"category": ["Poor", "Fair", "Good"]},
            text=quality["share"].map("{:.0%}".format),
            labels={"cluster": "", "share": "Share of Cluster", "category": "Sleep Quality"},
            title="Sleep Quality Was Not Used to Build the Clusters"
        )

        fig_quality.update_yaxes(tickformat=".0%")
        fig_quality.update_traces(textfont_size=14)
        fig_quality.update_layout(**CHART_LAYOUT, height=460)

        st.plotly_chart(fig_quality, width="stretch", theme=None)

    # ------------------------------------------
    # COMPARE ONE VARIABLE  |  TAKEAWAY
    # ------------------------------------------

    box_left, box_right = st.columns([3, 2], gap="medium")

    with box_left:

        st.subheader("Compare the Clusters")

        box_options = {
            v.replace("_", " ").title(): v
            for v in profile.index[:8]
            if v != "doomscroller"
        }

        selected_box = st.selectbox(
            "Choose a Variable",
            list(box_options.keys()),
            key="cluster_box_var"
        )

        box_df = hc["data"].assign(
            cluster_name=hc["data"]["cluster"].map(cluster_names)
        )

        fig_box = px.box(
            box_df,
            x="cluster_name",
            y=box_options[selected_box],
            color="cluster",
            color_discrete_map=CLUSTER_COLORS,
            labels={"cluster_name": "", box_options[selected_box]: selected_box},
            title=f"{selected_box} by Cluster"
        )

        fig_box.update_layout(**CHART_LAYOUT, height=400, showlegend=False)

        st.plotly_chart(fig_box, width="stretch", theme=None)

    with box_right:

        st.subheader("Takeaway")

        data_hc = hc["data"]
        doom_share = data_hc.groupby("cluster")["doomscroller"].mean()
        poor_share = hc["quality_by_cluster"]["Poor"]
        good_share = hc["quality_by_cluster"]["Good"]
        debt = hc["outcome_means"]["weekly_sleep_debt_hours"]

        st.info(
            f"The clusters split people by doomscrolling: "
            f"**{doom_share[2]:.0%}** of Cluster 2 are doomscrollers, "
            f"compared with **{doom_share[1]:.0%}** of Cluster 1. "
            f"Cluster 2 also sleeps worse: **{poor_share[2]:.0%}** have "
            f"Poor sleep (vs. {poor_share[1]:.0%}), only "
            f"{good_share[2]:.0%} have Good sleep (vs. {good_share[1]:.0%}), "
            f"and they carry {debt[2]:.1f} hours of weekly sleep debt "
            f"(vs. {debt[1]:.1f})."
        )

        st.caption(
            f"The silhouette score of {hc['silhouette']:.2f} is low, so "
            "the two groups overlap a lot; they are tendencies, not "
            "sharply separate types."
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