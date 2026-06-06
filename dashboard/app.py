import streamlit as st
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "models/faiss_contracts.index"
METADATA_PATH = "models/contract_metadata.csv"

st.set_page_config(
    page_title="AI Federal Contract Intelligence",
    page_icon="🏛️",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .subtitle {
        font-size: 18px;
        color: #666;
        margin-bottom: 25px;
    }
    .result-card {
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #e6e6e6;
        background-color: #fafafa;
        margin-bottom: 18px;
    }
    .small-label {
        font-size: 13px;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_search_assets():
    index = faiss.read_index(INDEX_PATH)
    df = pd.read_csv(METADATA_PATH)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, df, model

index, df, model = load_search_assets()

st.markdown('<div class="main-title">🏛️ AI Federal Contract Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Semantic search, similarity retrieval, and procurement analytics over USAspending.gov federal contract awards.</div>',
    unsafe_allow_html=True
)

st.sidebar.title("Controls")
st.sidebar.caption("Filter the analytics views by agency and award value.")

agency_options = sorted(df["Awarding Agency"].dropna().unique())
selected_agency = st.sidebar.selectbox("Agency", ["All"] + agency_options)

min_amount = float(df["Award Amount"].min())
max_amount = float(df["Award Amount"].max())

amount_range = st.sidebar.slider(
    "Award amount range",
    min_value=min_amount,
    max_value=max_amount,
    value=(min_amount, max_amount)
)

filtered_df = df.copy()

if selected_agency != "All":
    filtered_df = filtered_df[filtered_df["Awarding Agency"] == selected_agency]

filtered_df = filtered_df[
    (filtered_df["Award Amount"] >= amount_range[0]) &
    (filtered_df["Award Amount"] <= amount_range[1])
]

total_awards = filtered_df["Award Amount"].sum()
avg_award = filtered_df["Award Amount"].mean() if len(filtered_df) > 0 else 0
median_award = filtered_df["Award Amount"].median() if len(filtered_df) > 0 else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Contracts", f"{len(filtered_df):,}")
col2.metric("Total Award Value", f"${total_awards:,.0f}")
col3.metric("Average Award", f"${avg_award:,.0f}")
col4.metric("Median Award", f"${median_award:,.0f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🔍 Semantic Search",
        "📊 Analytics",
        "💰 Largest Awards",
        "🧠 Auto Insights",
        "🔗 Similar Contracts"
    ]
)

with tab1:
    st.subheader("Semantic Contract Search")
    st.caption("Search contract descriptions by meaning, not just exact keywords.")

    query = st.text_input(
        "Ask a contract question",
        placeholder="Example: Microsoft cloud software contracts"
    )

    top_k = st.slider("Number of results", 1, 10, 5)

    if st.button("Search Contracts", type="primary") and query:
        query_embedding = model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = index.search(query_embedding, top_k)

        results = []

        for rank, idx in enumerate(indices[0], start=1):
            row = df.iloc[idx]

            result = {
                "Rank": rank,
                "Recipient Name": row["Recipient Name"],
                "Awarding Agency": row["Awarding Agency"],
                "Award Amount": row["Award Amount"],
                "Description": row["Description"],
                "Similarity Distance": distances[0][rank - 1],
            }
            results.append(result)

            description = str(row["Description"])
            short_description = description[:700] + "..." if len(description) > 700 else description

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="small-label">Result #{rank}</div>
                    <h4>{row['Recipient Name']}</h4>
                    <b>Agency:</b> {row['Awarding Agency']}<br>
                    <b>Award Amount:</b> ${row['Award Amount']:,.2f}<br>
                    <b>Similarity Distance:</b> {distances[0][rank - 1]:.4f}<br><br>
                    {short_description}
                </div>
                """,
                unsafe_allow_html=True
            )

        results_df = pd.DataFrame(results)

        st.download_button(
            label="Download search results as CSV",
            data=results_df.to_csv(index=False),
            file_name="search_results.csv",
            mime="text/csv"
        )

with tab2:
    st.subheader("Federal Spending Analytics")

    if len(filtered_df) == 0:
        st.warning("No contracts match the selected filters.")
    else:
        agency_spend = (
            filtered_df.groupby("Awarding Agency")["Award Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        vendor_spend = (
            filtered_df.groupby("Recipient Name")["Award Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        st.write("### Top Agencies by Award Value")
        st.bar_chart(agency_spend)

        st.write("### Top Vendors by Award Value")
        st.bar_chart(vendor_spend)

        if "start_year" in filtered_df.columns:
            yearly_spend = (
                filtered_df.groupby("start_year")["Award Amount"]
                .sum()
                .sort_index()
            )

            st.write("### Spending by Start Year")
            st.line_chart(yearly_spend)

with tab3:
    st.subheader("Largest Federal Contract Awards")

    if len(filtered_df) == 0:
        st.warning("No contracts match the selected filters.")
    else:
        largest_awards = filtered_df[
            [
                "Recipient Name",
                "Awarding Agency",
                "Award Amount",
                "Description"
            ]
        ].sort_values(by="Award Amount", ascending=False).head(25).copy()

        largest_awards["Award Amount"] = largest_awards["Award Amount"].apply(
            lambda x: f"${x:,.2f}"
        )

        largest_awards["Description"] = largest_awards["Description"].astype(str).apply(
            lambda x: x[:160] + "..." if len(x) > 160 else x
        )

        st.dataframe(
            largest_awards,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download largest awards as CSV",
            data=largest_awards.to_csv(index=False),
            file_name="largest_awards.csv",
            mime="text/csv"
        )

with tab4:
    st.subheader("Auto-Generated Procurement Insights")

    if len(filtered_df) == 0:
        st.warning("No contracts available for insight generation.")
    else:
        top_agency = (
            filtered_df.groupby("Awarding Agency")["Award Amount"]
            .sum()
            .sort_values(ascending=False)
            .index[0]
        )

        top_vendor = (
            filtered_df.groupby("Recipient Name")["Award Amount"]
            .sum()
            .sort_values(ascending=False)
            .index[0]
        )

        largest_contract = filtered_df.sort_values(
            by="Award Amount",
            ascending=False
        ).iloc[0]

        top_10_vendor_total = (
            filtered_df.groupby("Recipient Name")["Award Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .sum()
        )

        vendor_concentration = (
            top_10_vendor_total / total_awards * 100
            if total_awards > 0 else 0
        )

        st.markdown("### Executive Summary")

        st.info(
            f"""
            This view contains **{len(filtered_df):,} federal contract awards** with a combined value of 
            **${total_awards:,.0f}**. The highest-spending agency is **{top_agency}**, and the top vendor 
            by total award value is **{top_vendor}**.
            """
        )

        st.markdown("### Key Findings")
        st.write(f"- The largest individual award is to **{largest_contract['Recipient Name']}** from **{largest_contract['Awarding Agency']}**, valued at **${largest_contract['Award Amount']:,.2f}**.")
        st.write(f"- The top 10 vendors account for approximately **{vendor_concentration:.1f}%** of filtered award value.")
        st.write(f"- The average contract value in this view is **${avg_award:,.2f}**, while the median is **${median_award:,.2f}**.")
        st.write("- Semantic search allows analysts to find relevant contracts even when the exact search terms do not appear in the description.")
        st.write("- This platform supports vendor intelligence, agency spending analysis, and federal market research workflows.")

with tab5:
    st.subheader("Similar Contract Recommendations")
    st.caption("Select a contract and retrieve semantically similar awards from the FAISS index.")

    contract_labels = (
        df["Recipient Name"].astype(str)
        + " | "
        + df["Awarding Agency"].astype(str)
        + " | $"
        + df["Award Amount"].apply(lambda x: f"{x:,.0f}")
    )

    selected_contract = st.selectbox(
        "Choose a contract",
        contract_labels.tolist()
    )

    selected_row_index = contract_labels.tolist().index(selected_contract)
    selected_row = df.iloc[selected_row_index]

    st.markdown("### Selected Contract")
    st.write(f"**Recipient:** {selected_row['Recipient Name']}")
    st.write(f"**Agency:** {selected_row['Awarding Agency']}")
    st.write(f"**Award Amount:** ${selected_row['Award Amount']:,.2f}")
    st.write(str(selected_row["Description"])[:700])

    if st.button("Find Similar Contracts", type="primary"):
        contract_text = str(selected_row["contract_text"])

        query_embedding = model.encode([contract_text])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = index.search(query_embedding, 6)

        st.write("### Similar Contracts")

        for rank, idx in enumerate(indices[0][1:], start=1):
            row = df.iloc[idx]

            description = str(row["Description"])
            short_description = description[:500] + "..." if len(description) > 500 else description

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="small-label">Similar Result #{rank}</div>
                    <h4>{row['Recipient Name']}</h4>
                    <b>Agency:</b> {row['Awarding Agency']}<br>
                    <b>Award Amount:</b> ${row['Award Amount']:,.2f}<br><br>
                    {short_description}
                </div>
                """,
                unsafe_allow_html=True
            )