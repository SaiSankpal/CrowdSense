import os
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="CrowdSense",
    #page_icon="👥",
    layout="wide"
)


st.title(" CrowdSense")
st.subheader(
    "AI-Based Drone Crowd Monitoring & Density Analysis"
)


CSV_PATH = "outputs/crowd_analytics.csv"
VIDEO_PATH = "outputs/crowd_analysis.mp4"


if not os.path.exists(CSV_PATH):

    st.warning(
        "No analytics data found. "
        "Run src/main.py first."
    )

    st.stop()


df = pd.read_csv(
    CSV_PATH
)


# ---------------------------------------
# METRICS
# ---------------------------------------

latest = df.iloc[-1]

current_people = int(
    latest["tracked_people"]
)

maximum_people = int(
    df["tracked_people"].max()
)

average_people = round(
    df["tracked_people"].mean(),
    2
)

maximum_density = int(
    df["hotspot_density"].max()
)


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Current People",
    current_people
)

col2.metric(
    "Maximum People",
    maximum_people
)

col3.metric(
    "Average People",
    average_people
)

col4.metric(
    "Maximum Zone Density",
    maximum_density
)


# ---------------------------------------
# DENSITY STATUS
# ---------------------------------------

st.divider()

density_level = latest["density_level"]

if density_level == "HIGH":

    st.error(
        "🔴 HIGH CROWD DENSITY"
    )

elif density_level == "MEDIUM":

    st.warning(
        "🟡 MEDIUM CROWD DENSITY"
    )

else:

    st.success(
        "🟢 LOW CROWD DENSITY"
    )


# ---------------------------------------
# PEOPLE COUNT GRAPH
# ---------------------------------------

st.divider()

st.subheader(
    "People Count Over Time"
)

chart_data = df[
    [
        "timestamp",
        "tracked_people"
    ]
].set_index("timestamp")

st.line_chart(
    chart_data
)


# ---------------------------------------
# DENSITY GRAPH
# ---------------------------------------

st.subheader(
    "Maximum Density Over Time"
)

density_chart = df[
    [
        "timestamp",
        "hotspot_density"
    ]
].set_index("timestamp")

st.line_chart(
    density_chart
)


# ---------------------------------------
# DATA
# ---------------------------------------

st.subheader(
    "Crowd Analytics"
)

st.dataframe(
    df,
    use_container_width=True
)


# ---------------------------------------
# VIDEO
# ---------------------------------------

if os.path.exists(VIDEO_PATH):

    st.divider()

    st.subheader(
        "Processed Crowd Analysis Video"
    )

    st.video(
        VIDEO_PATH
    )