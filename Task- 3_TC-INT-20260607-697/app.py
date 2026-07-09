import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# Load model files
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

st.set_page_config(
    page_title="Smart Electricity Predictor",
    page_icon="⚡",
    layout="wide"
)

numerical_cols = ['Family_Members', 'Num_Rooms', 'AC_Hours', 'Fan_Hours',
                   'Refrigerator_Hours', 'Washing_Machine_Hours',
                   'Water_Motor_Hours', 'Lighting_Hours', 'Outdoor_Temperature_C']

BENCHMARKS = {
    'AC_Hours': 2.45,
    'Fan_Hours': 6.07,
    'Washing_Machine_Hours': 0.70,
}

TARIFF_PER_KWH = 55.0

# Each "room" card on screen maps to one or two of the model's real input
# features - the room is just a friendlier way to group and label the same
# sliders the model actually uses
ROOMS = {
    "Bedroom & Living Area": {"icon": "🛏️", "color": "#4A6FA5", "features": ["AC_Hours", "Fan_Hours"]},
    "Kitchen": {"icon": "🍽️", "color": "#C97B4A", "features": ["Refrigerator_Hours"]},
    "Laundry Room": {"icon": "🧺", "color": "#5B9279", "features": ["Washing_Machine_Hours"]},
    "Utility / Water Pump": {"icon": "💧", "color": "#3D7EA6", "features": ["Water_Motor_Hours"]},
    "Whole House Lighting": {"icon": "💡", "color": "#C9A24A", "features": ["Lighting_Hours"]},
}

SLIDER_CONFIG = {
    "AC_Hours": ("AC (hrs/day)", 0.0, 16.0, 3.0, 0.5),
    "Fan_Hours": ("Fan (hrs/day)", 0.0, 20.0, 6.0, 0.5),
    "Refrigerator_Hours": ("Refrigerator (hrs/day)", 0.0, 24.0, 23.5, 0.5),
    "Washing_Machine_Hours": ("Washing Machine (hrs/day)", 0.0, 5.0, 0.7, 0.1),
    "Water_Motor_Hours": ("Water Motor (hrs/day)", 0.0, 6.0, 1.2, 0.1),
    "Lighting_Hours": ("Lighting (hrs/day)", 0.0, 20.0, 4.0, 0.5),
}

# ---- Custom styling for the room cards ----
st.markdown("""
<style>
.room-card {
    border-radius: 14px;
    padding: 14px 10px;
    text-align: center;
    color: white;
    font-weight: 600;
    font-size: 15px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.15);
    margin-bottom: 6px;
}
.tip-card {
    background-color: #f0f4f8;
    border-left: 5px solid #4A6FA5;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)


# Helper functions
def prepare_input(house_type, family_members, num_rooms, appliance_values,
                   outdoor_temp, season, day_type):
    row = {}
    row['Family_Members'] = family_members
    row['Num_Rooms'] = num_rooms
    row['AC_Hours'] = appliance_values['AC_Hours']
    row['Fan_Hours'] = appliance_values['Fan_Hours']
    row['Refrigerator_Hours'] = appliance_values['Refrigerator_Hours']
    row['Washing_Machine_Hours'] = appliance_values['Washing_Machine_Hours']
    row['Water_Motor_Hours'] = appliance_values['Water_Motor_Hours']
    row['Lighting_Hours'] = appliance_values['Lighting_Hours']
    row['Outdoor_Temperature_C'] = outdoor_temp
    row['Day_Type'] = 1 if day_type == 'Holiday' else 0

    row['Total_Appliance_Hours'] = sum(appliance_values.values())
    row['Family_Size_Per_Room'] = family_members / num_rooms

    for ht in ['Apartment', 'House', 'Villa']:
        row[f'House_Type_{ht}'] = 1 if house_type == ht else 0
    for s in ['Summer', 'Winter', 'Monsoon', 'Spring']:
        row[f'Season_{s}'] = 1 if season == s else 0

    input_data = pd.DataFrame([row]).reindex(columns=feature_names, fill_value=0)
    input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])
    return input_data


def get_recommendations(av, daily_kwh):
    recs = []

    ac_diff = av['AC_Hours'] - BENCHMARKS['AC_Hours']
    if ac_diff > 1.5:
        monthly_savings = ac_diff * 1.5 * 30 * TARIFF_PER_KWH
        recs.append(f"Your AC usage ({av['AC_Hours']} hrs/day) is about {round(ac_diff, 1)} hours above "
                    f"the typical household. Cutting back toward the {BENCHMARKS['AC_Hours']} hr "
                    f"average could save roughly PKR {monthly_savings:,.0f}/month.")

    fan_diff = av['Fan_Hours'] - BENCHMARKS['Fan_Hours']
    if fan_diff > 2:
        recs.append(f"Fan usage ({av['Fan_Hours']} hrs/day) is well above the {BENCHMARKS['Fan_Hours']} "
                    f"hr average — check for fans left running in empty rooms.")

    if av['Refrigerator_Hours'] > 23:
        recs.append("Refrigerator runs nearly 24/7 and quietly adds up over a month — "
                    "regular defrosting and checking the door seal can trim this by 5-8%.")

    if av['Washing_Machine_Hours'] - BENCHMARKS['Washing_Machine_Hours'] > 0.5:
        recs.append("Washing machine usage is above average — batching loads instead of "
                    "running small, frequent cycles can meaningfully cut usage.")

    if daily_kwh > 15:
        recs.append(f"Your predicted daily usage ({daily_kwh} kWh) is on the higher side — "
                    "AC and Fan hours are the biggest levers to bring this down.")
    else:
        recs.append(f"Your predicted daily usage ({daily_kwh} kWh) is reasonably efficient for a household this size.")

    return recs[:5]


def make_gauge(daily_kwh):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=daily_kwh,
        number={'suffix': " kWh", 'font': {'size': 34}},
        title={'text': "Predicted Daily Consumption", 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, 30]},
            'bar': {'color': "#2c3e50"},
            'steps': [
                {'range': [0, 10], 'color': "#8fd19e"},
                {'range': [10, 18], 'color': "#f5d76e"},
                {'range': [18, 30], 'color': "#e77c6c"},
            ],
        }
    ))
    fig.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20))
    return fig


# ---- Page header ----
st.title("⚡ Smart Electricity Consumption Predictor")
st.caption("Click into a room below to adjust its appliances — everything updates live, no submit button.")

# ---- Household setup (not appliance-specific) ----
with st.container():
    c1, c2, c3, c4, c5 = st.columns(5)
    house_type = c1.selectbox("House Type", ["Apartment", "House", "Villa"])
    family_members = c2.number_input("Family Members", min_value=1, max_value=12, value=4)
    num_rooms = c3.number_input("Number of Rooms", min_value=1, max_value=12, value=4)
    season = c4.selectbox("Season", ["Summer", "Winter", "Monsoon", "Spring"])
    day_type = c5.selectbox("Day Type", ["Working Day", "Holiday"])
    outdoor_temp = st.slider("🌡️ Outdoor Temperature (°C)", 5, 48, 30)

st.divider()

# ---- Clickable house rooms ----
if "active_room" not in st.session_state:
    st.session_state.active_room = list(ROOMS.keys())[0]

st.subheader("🏠 Your Virtual Household")
room_cols = st.columns(len(ROOMS))
for col, (room_name, room_info) in zip(room_cols, ROOMS.items()):
    with col:
        st.markdown(
            f"<div class='room-card' style='background-color:{room_info['color']};'>"
            f"{room_info['icon']}<br>{room_name}</div>",
            unsafe_allow_html=True
        )
        if st.button("Adjust", key=f"btn_{room_name}", width='stretch'):
            st.session_state.active_room = room_name

active = st.session_state.active_room
active_info = ROOMS[active]

st.markdown(f"### {active_info['icon']} {active} — Appliance Settings")
slider_cols = st.columns(len(active_info["features"]))
for col, feat in zip(slider_cols, active_info["features"]):
    label, lo, hi, default, step = SLIDER_CONFIG[feat]
    with col:
        st.slider(label, lo, hi, default, step, key=f"slider_{feat}")

# Pull every appliance's current value from session_state, whether or not
# its slider is visible right now - Streamlit keeps widget values in
# session_state across reruns even when the widget isn't drawn that run
appliance_values = {}
for feat, (label, lo, hi, default, step) in SLIDER_CONFIG.items():
    key = f"slider_{feat}"
    appliance_values[feat] = st.session_state.get(key, default)

st.divider()

# ---- Live prediction (recalculated on every interaction, no button) ----
input_data = prepare_input(house_type, family_members, num_rooms, appliance_values,
                            outdoor_temp, season, day_type)
daily_kwh = max(round(float(model.predict(input_data)[0]), 2), 0.5)
monthly_kwh = round(daily_kwh * 30, 1)
monthly_bill = round(monthly_kwh * TARIFF_PER_KWH, 0)

size_adjusted_median = 11.25 * (1 + 0.06 * (family_members - 4))
eff_score = int(max(0, min(100, round(100 - ((daily_kwh / max(size_adjusted_median, 1)) - 1) * 80))))

left, right = st.columns([1, 1])

with left:
    st.plotly_chart(make_gauge(daily_kwh), width='stretch')

with right:
    m1, m2 = st.columns(2)
    m1.metric("Monthly Usage", f"{monthly_kwh} kWh")
    m2.metric("Est. Monthly Bill", f"PKR {monthly_bill:,.0f}")

    if eff_score >= 85:
        badge = "🌱 Excellent"
    elif eff_score >= 60:
        badge = "⚡ Good"
    else:
        badge = "🔥 Needs Improvement"
    st.metric("Energy Efficiency Score", f"{eff_score} / 100", badge)
    st.progress(eff_score / 100)

st.subheader("🔌 Peak Usage Breakdown")
breakdown = pd.Series({
    "AC": appliance_values['AC_Hours'] * 1.5,
    "Fan": appliance_values['Fan_Hours'] * 0.075 * max(1, family_members / 2),
    "Refrigerator": appliance_values['Refrigerator_Hours'] * 0.15,
    "Washing Machine": appliance_values['Washing_Machine_Hours'] * 0.5,
    "Water Motor": appliance_values['Water_Motor_Hours'] * 0.75,
    "Lighting": appliance_values['Lighting_Hours'] * 0.06 * num_rooms,
}).sort_values(ascending=False)
st.bar_chart(breakdown)

st.subheader("💡 Personalized Energy-Saving Recommendations")
recommendations = get_recommendations(appliance_values, daily_kwh)
for r in recommendations:
    st.markdown(f"<div class='tip-card'>{r}</div>", unsafe_allow_html=True)

st.caption("Tariff assumed: PKR 55/kWh")
