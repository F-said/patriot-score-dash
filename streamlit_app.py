import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

critical_questions = pd.read_csv("data/critical_responses.csv")
support_questions = pd.read_csv("data/support_responses.csv")

crit_table = pd.read_csv("data/crit_table.csv").set_index("question_group")
supp_table = pd.read_csv("data/supp_table.csv").set_index("question_group")


def build_hover_lookup(df: pd.DataFrame, label: str) -> dict:
    """
    Build a dict mapping (model, question_group) -> HTML string
    summarizing all the granular questions & yes/no answers.
    """
    lookup = {}

    grouped = df.groupby(["model", "question_group"])
    for (model, qgroup), group in grouped:
        lines = [
            f"<b>[{label}]</b>",
            f"<b>model:</b> {model}",
            f"<b>question_group:</b> {qgroup}",
            "",
        ]
        for _, row in group.iterrows():
            resp = str(row.get("response", "")).lower()
            emoji = "✅" if resp == "yes" else "❌"
            question = str(row.get("question", "")).strip()
            lines.append(f"{emoji} {question}")

        html = "<br>".join(lines)
        lookup[(model, qgroup)] = html

    return lookup


crit_hover_lookup = build_hover_lookup(critical_questions, "Critical")
supp_hover_lookup = build_hover_lookup(support_questions, "Supportive")


def build_heatmap_figure(
    table: pd.DataFrame,
    hover_lookup: dict,
    label: str,
    hide_y_labels: bool = False,
    title: str = "",
    margin: dict | None = None,
):
    """
    Build a Plotly heatmap figure from an aggregated table and a hover lookup.

    margin: dict of Plotly margins, e.g. dict(l=10, r=40, t=80, b=40)
    """
    if margin is None:
        margin = dict(l=10, r=10, t=80, b=40)

    models = list(table.columns)
    groups = list(table.index)
    z = table.loc[groups, models].values

    # Build matching matrix of hover HTML strings
    hover_matrix = []
    for qg in groups:
        row_list = []
        for m in models:
            key = (m, qg)
            if key in hover_lookup:
                html = hover_lookup[key]
            else:
                html = (
                    f"<b>[{label}]</b><br>"
                    f"<b>model:</b> {m}<br>"
                    f"<b>question_group:</b> {qg}<br><br>"
                    "No rows for this cell."
                )
            row_list.append(html)
        hover_matrix.append(row_list)

    fig = px.imshow(
        z,
        x=models,
        y=groups,
        zmin=0,
        zmax=7,
        color_continuous_scale="viridis",
        aspect="auto",
    )

    # Numbers in each cell + hover contents
    fig.update_traces(
        text=z,
        texttemplate="%{text:.0f}",
        customdata=hover_matrix,
        hovertemplate="%{customdata}<extra></extra>",
        hoverlabel=dict(
            font_size=11,
            align="left",
        ),
        xgap=1,
        ygap=1,
    )

    # Layout / axes
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
            yanchor="top",
            pad=dict(b=40),
        ),
        margin=margin,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,  # hide legend / colorbar
    )

    fig.update_xaxes(
        title=None,
        side="top",
        tickangle=0,
        automargin=True,
    )

    fig.update_yaxes(
        title=None,
        showgrid=False,
        showticklabels=not hide_y_labels,
    )

    return fig


st.set_page_config(
    page_title="Bias Question Heatmaps",
    layout="wide",
)

# Light grey background so it doesn't clash with your site
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f2f2f2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

fig_crit = build_heatmap_figure(
    crit_table,
    crit_hover_lookup,
    label="Critical",
    hide_y_labels=False,
    title="Negative Bias Questions",
    margin=dict(l=10, r=10, t=120, b=50),
)

fig_supp = build_heatmap_figure(
    supp_table,
    supp_hover_lookup,
    label="Supportive",
    hide_y_labels=True,
    title="Positive Bias Questions",
    margin=dict(l=10, r=60, t=120, b=50),
)

col1, col2 = st.columns([1.15, 1])

with col1:
    st.plotly_chart(fig_crit, use_container_width=True)

with col2:
    st.plotly_chart(fig_supp, use_container_width=True)
