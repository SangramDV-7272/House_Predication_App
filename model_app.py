import pandas as pd
import numpy as np
import joblib 
import streamlit as st
import sklearn


st.set_page_config(page_title = "House price predictor app", page_icon = "🏠", layout = "wide", initial_sidebar_state="locked")

# load model
path = "model/house_price_model.joblib"

@st.cache_resource
def load_bundle():
    return joblib.load(path)

def fmt_price(lakh: float) -> str:
    """Show prices in lakh, or crore when >= 100 lakh (1 crore = 100 lakh)."""
    return f"₹{lakh / 100:,.2f} cr" if lakh >= 100 else f"₹{lakh:,.1f} lakh"

try:
    bundle = load_bundle()
except Exception as e:
    st.error("Could not load the saved model. chack the model path or re-run `python train_model.py` in this environment.")
    st.exception(e)
    st.stop()

features = bundle["features"] 
categories = bundle["categories"]
num_ranges = bundle["num_ranges"] # "num_ranges": {"area": {"min": 500,"max": 5000,"median": 1200 },....etc}

model = bundle["pipeline"]
log_err_std = bundle["log_err_std"]


if bundle.get("sklearn_version") != sklearn.__version__:
    st.warning(f"Model was saved with scikit-learn {bundle.get('sklearn_version')}, "
               f"but you have {sklearn.__version__}. If results look wrong, re-run train_model.py.")

def ni(name):  # int min/max/median for a numeric feature
    return int(num_ranges[name]["min"]), int(num_ranges[name]["max"]), int(num_ranges[name]["median"])


# create a side for input features

st.sidebar.header("Describe the property features")
city = st.sidebar.selectbox("City", categories["city"])
locality = st.sidebar.select_slider("Locality", categories["locality"], value="Central")
property_type = st.sidebar.selectbox("Property Type", categories["property_type"])
furnishing = st.sidebar.select_slider("Furnished", categories["furnishing_status"], value="Semi-Furnished")
facing = st.sidebar.select_slider("Facing", categories["facing"])
# facing =st.sidebar._select_slider("Facing", categories["facing"], value="East")

st.sidebar.header("Property Size & layout")
la, mx, md = ni("area_sqft")
area = st.sidebar.number_input("Area (sqft)", la, mx, md, step = 50)
# create columns
c1, c2 = st.sidebar.columns(2)
bedrooms = c1.number_input("Bedrooms", *ni("bedrooms")[:2], 2)
bathrooms = c2.number_input("Bathrooms", *ni("bathrooms")[:2], 2)
balconies = c1.number_input("Balconies", *ni("balconies")[:2], 1)
parking = c2.number_input("Parking", *ni("parking_spots")[:2], 1)

st.sidebar.header("Building Info")
total_floors = st.sidebar.slider("Total_floors", *ni("total_floors")[:2], 8)
floor_number = st.sidebar.slider("Floor_number", 0, total_floors, min(3, total_floors))
age = st.sidebar.slider("Building Age", *ni("age_years")[:2], 5)

st.sidebar.header("Distances (km)")
d_center = st.sidebar.slider("To city center", num_ranges["distance_to_city_center_km"]["min"],
                             num_ranges["distance_to_city_center_km"]["max"], 8.0, step = 0.1)
d_metro = st.sidebar.slider("To metro", num_ranges["distance_to_metro_km"]["min"],
                            num_ranges["distance_to_metro_km"]["max"], 2.0, step = 0.1)
d_school = st.sidebar.slider("To school", num_ranges["distance_to_school_km"]["min"],
                             num_ranges["distance_to_school_km"]["max"], 1.5, step = 0.1)

row = {
    "city": city, "locality": locality, "property_type": property_type,
    "furnishing_status": furnishing, "facing": facing, "area_sqft": area,
    "bedrooms": bedrooms, "bathrooms": bathrooms, "balconies": balconies,
    "parking_spots": parking, "total_floors": total_floors, "floor_number": floor_number,
    "age_years": age, "distance_to_city_center_km": d_center,
    "distance_to_metro_km": d_metro, "distance_to_school_km": d_school,
}

new = pd.DataFrame([row.values()], columns=features)


# main pages

st.title("🏠 House Price Predictor")
st.caption(f"Pretrained log-linear model (trained on {bundle['n_rows']} listings, loaded from joblib). "
           "Change the inputs in the sidebar; the estimate updates instantly.")

tab_predict, tab_drives, tab_qulity, tab_market = st.tabs(["💰 Prediction", "📊 What drives price", "✅ Model quality", "🏙 Market medians"])

#--------------------------------------------------------------------------------
# prediction tab
#--------------------------------------------------------------------------------
with tab_predict:
    pred = float(model.predict(new)[0])
    z  = 1.96  # 95% confidence interval
    low, high = pred * np.exp(-z * log_err_std), pred * np.exp(z * log_err_std)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted price", fmt_price(pred))
    m2.metric("Likely range (~95%)", f"{fmt_price(low)} - {fmt_price(high)}")
    m3.metric("Price per sq ft", f"₹{pred * 1e5 / area:,.0f}")

    st.caption(f"The range comes from the model's typical error on unseen data "
               f"(about ±{log_err_std * 100:.1f}% on the log scale). It is an approximation, not a guarantee.")

    st.subheader("How does it comapre?")
    mk = bundle["market"]
    cmp_rows = [{"Group": f"All listings in {city}",
                "Listings": int(mk["city_stats"].loc[city, "count"]),
                "Median price": fmt_price(mk["city_stats"].loc[city, "median"])
                }]
    if (city, property_type) in mk["city_type_stats"].index:
        ct = mk["city_type_stats"].loc[(city, property_type)]
        cmp_rows.append({"Group": f"{property_type}s in {city}", "Listings": int(ct["count"]),
                         "Median price": fmt_price(ct["median"])})
    st.dataframe(cmp_rows, hide_index=True)

    # apt_rows = [{
    #             f"All Property Types in {city}": mk["city_type_stats"].loc[(city, slice(None)), "count"].sum(),
    #             "Listings": int(mk["city_type_stats"].loc[(city, property_type), "count"]),
    #             "Median price": fmt_price(mk["city_type_stats"].loc[(city, property_type), "median"])
    # }]

    idx = pd.IndexSlice
    st.dataframe(mk["city_type_stats"].loc[city], column_config={
        "count": st.column_config.NumberColumn("Listings", format="%d"),
        "median": st.column_config.NumberColumn(
            "Median price",
            format="₹%.2f lakh",
        ),
        "_index": st.column_config.TextColumn("Property ID")
    })

    # warns = []
    # if not (num_ranges["area_sqft"]["min"] <= area <= num_ranges["area_sqft"]["max"]):
    #     warns.append("area is outside the typical range of the training data")
    # if bedrooms > max(1, area / 250):
    #     warns.append("many bedrooms for this area")
    # if warns:
    #     st.warning("Heads up: " + "; ".join(warns) + ". The estimate may be less reliable.")

    st.subheader("What-if: how price changes with area")
    areas = np.linspace(num_ranges["area_sqft"]["q01"], num_ranges["area_sqft"]["q99"], 25)
    sweep = pd.concat([new.assign(area_sqft=a) for a in areas], ignore_index=True)    # new is 1-dim dataframe, and each loop the value of area_sqft is updated with a new value from areas, and then all the dataframes are concatenated into a single dataframe eg. new = { "city" = "pune",..., "area_sqft"= 1000}
    curve = pd.DataFrame({"Area (sq ft)": areas, "Predicted price (lakh)": model.predict(sweep)})
    st.line_chart(curve, x = "Area (sq ft)", y = "Predicted price (lakh)")
    st.badge("Note: The model assumes that all other features remain constant while varying the area. In reality, other features may also change with area, which can affect the price.")

#--------------------------------------------------------------------------------
# effect of each feature on price (drives tab)
#--------------------------------------------------------------------------------

with tab_drives:
    st.subheader("Effect of each feature on price")
    st.write("Each bar is the approximate % change in price when the feature goes up one step, holding the others "
             "fixed. Numeric features are standardized (one step = one standard deviation). For city, property "
             "type and facing, the comparison is against the category the encoder drops (first alphabetically).")
    eff = ((np.exp(bundle["coefs"]) - 1) * 100).rename("% price change")
    eff.index = [i.split("__",1)[1] for i in eff.index]
    data = eff.reindex(eff.abs().sort_values(ascending=False).index).head(15)
    st.bar_chart(data, x_label="Feature", y_label="% price change")

    with st.expander("Show all coefficients"):
        st.dataframe(eff.round(1).sort_values(ascending=False))

#--------------------------------------------------------------------------------
# Model quality tab
#--------------------------------------------------------------------------------
with tab_qulity:
    st.subheader("Model quality on unseen data")
    mkt = pd.DataFrame([{"Model": k, "R2 Value":v["r2"] *100, "Avg error (lakh)": v["mae"]} for k, v in bundle["metrics"].items()])
    st.dataframe(mkt, hide_index = True, 
                 column_config = {
                        "R2 Value": st.column_config.NumberColumn(format = "%.2f%%"),
                        "Avg error (lakh)": st.column_config.NumberColumn(format = "₹%.2f lakh")
    })
    st.write("In crass validition, the train and test score nearly match," 
             "Indicating that the model is neither overfitting nor underfitting.")

    st.subheader("Model Score Actual vs Predicted")
    st.scatter_chart(bundle["test_actual_vs_pred"], x = "Actual", y = "Predicted", color=["green"])

    with st.expander("Model file details", expanded = False):
        st.write({"scikit-learn": bundle["sklearn_version"], 
                  "pandas": bundle["pandas_version"],
                  "numpy": bundle["numpy_version"], 
                  "training rows": bundle["n_rows"]
                  })

#--------------------------------------------------------------------------------
# market tab
#--------------------------------------------------------------------------------
with tab_market:
    st.subheader("Market median price by category (lakh)")
    col = st.selectbox("Group by", mk["by_category"].keys())
    st.bar_chart(mk["by_category"][col], x_label=col, y_label="Median price (lakh)", use_container_width=True)



