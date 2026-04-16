import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False

st.title("📊 Meeting Growth Visualizer")

# ======================
# AOV presets
# ======================
AOV_PRESETS = {
    "Home & Living": {
        "Kitchenware": 39.68,
        "Pet Supplies": 29.10,
        "Sports & Outdoor": 127.82,
        "Textiles & Soft Furnishings": 41.68,
        "Tools & Hardware": 34.52,
        "Luggage & Bags": 90.05,
        "Shoes": 70.03,
        "Menswear & Underwear": 53.44,
        "Modest Fashion": 19.42,
        "Womenswear & Underwear": 22.34,
        "Furniture": 145.52,
        "Home Improvement": 53.59,
        "Home Supplies": 27.34,
    },
    "Electronics": {
        "Phones & Electronics": 55.14,
        "Computers & Office Equipment": 59.85,
        "Household Appliances": 59.79,
        "Automotive & Motorcycle": 41.19,
        "Collectibles": 77.02,
        "Beauty & Personal Care": 34.14,
        "Baby & Maternity": 51.12,
        "Books, Magazines & Audio": 21.11,
    }
}

# ======================
# Sidebar inputs
# ======================
st.sidebar.header("Global Settings")

n_products = st.sidebar.number_input("Number of products", 1, 10, 3)

promo_60d = st.sidebar.checkbox("60-day fee promo (5%)", True)
fulfillment_cost = st.sidebar.number_input("Fulfillment €/order", value=6.0)

sample_product_cost = st.sidebar.number_input("Sample product €/unit", value=30.0)
sample_ship_cost = st.sidebar.number_input("Sample shipping €/unit", value=5.0)

affiliate_share = st.sidebar.slider("Affiliate GMV share", 0.0, 1.0, 0.4)
affiliate_commission = st.sidebar.slider("Affiliate commission", 0.0, 0.5, 0.15)

weeks = st.sidebar.slider("Weeks per phase", 2, 8, 4)

# ======================
# Product table
# ======================
st.subheader("Product Setup")

products = []
for i in range(n_products):
    st.markdown(f"### Product {chr(65+i)}")

    col1, col2, col3 = st.columns(3)

    with col1:
        share = st.number_input(f"Share {i}", value=1.0, key=f"s{i}")

    with col2:
        family = st.selectbox(f"Family {i}", list(AOV_PRESETS.keys()), key=f"f{i}")

    with col3:
        category = st.selectbox(f"Category {i}", list(AOV_PRESETS[family].keys()), key=f"c{i}")

    aov = st.number_input(f"AOV {i}", value=AOV_PRESETS[family][category], key=f"a{i}")
    margin = st.slider(f"Margin {i}", 0.05, 0.9, 0.4, key=f"m{i}")
    fee = st.selectbox(f"Fee {i}", [0.07, 0.09], key=f"fee{i}")

    products.append({
        "Share": share,
        "AOV": aov,
        "Margin": margin,
        "Fee": fee
    })

df = pd.DataFrame(products)

# Normalize share
df["Share"] = df["Share"].clip(lower=0)
df["ShareNorm"] = df["Share"] / df["Share"].sum()

# ======================
# Core calc
# ======================
def run_phase(g0, g1, ads_rate, samples_per_week):
    rows = []
    gmv_series = np.linspace(g0, g1, weeks)

    for i in range(weeks):
        gmv = gmv_series[i]

        rev = gmv * df["ShareNorm"]
        orders = (rev / df["AOV"]).sum()

        cogs = (rev * (1 - df["Margin"])).sum()
        platform_fee = (rev * df["Fee"]).sum()

        ads = gmv * ads_rate
        samples = samples_per_week * (sample_product_cost + sample_ship_cost)
        fulfillment = orders * fulfillment_cost

        aff_gmv = gmv * affiliate_share
        commission = aff_gmv * affiliate_commission

        total_cost = cogs + ads + samples + fulfillment + platform_fee + commission
        profit = gmv - total_cost

        rows.append({
            "Week": i+1,
            "GMV": gmv,
            "Cost": total_cost,
            "Profit": profit
        })

    return pd.DataFrame(rows)

# ======================
# Run button
# ======================
if st.button("Generate"):
    phases = [
        ("Phase 1", 0, 10000, 0.0, 30),
        ("Phase 2", 10000, 30000, 0.05, 25),
        ("Phase 3", 30000, 100000, 0.1, 20),
    ]

    for name, g0, g1, ads, samp in phases:
        st.subheader(name)
        dfp = run_phase(g0, g1, ads, samp)

        fig, ax = plt.subplots()
        ax.plot(dfp["Week"], dfp["GMV"], label="GMV")
        ax.plot(dfp["Week"], dfp["Cost"], label="Cost")
        ax.plot(dfp["Week"], dfp["Profit"], label="Profit")
        ax.legend()

        st.pyplot(fig)
        st.dataframe(dfp)
