import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data_raw"
PROCESSED_DIR = BASE_DIR / "data_processed"

PROCESSED_DIR.mkdir(exist_ok=True)

HEALTH_FILE = RAW_DIR / "health_nutrition_mortality_economic.csv"
PM25_FILE = RAW_DIR / "pm25_global_air_pollution_2010_2017.csv"

COUNTRY_MAPPING = {
    "Congo, Dem. Rep.": "Democratic Republic of Congo",
    "Congo, Rep.": "Congo",
    "Czech Republic": "Czechia",
    "Egypt, Arab Rep.": "Egypt",
    "Iran, Islamic Rep.": "Iran",
    "Korea, Rep.": "South Korea",
    "Russian Federation": "Russia",
    "United States": "United States of America",
    "Vietnam": "Viet Nam",
}


def standardize_country(name):
    if pd.isna(name):
        return name
    name = str(name).strip()
    return COUNTRY_MAPPING.get(name, name)


def main():
    health = pd.read_csv(HEALTH_FILE)
    pm25 = pd.read_csv(PM25_FILE)

    health.columns = health.columns.str.strip()
    pm25.columns = pm25.columns.str.strip()

    year_columns = [str(year) for year in range(2010, 2018)]

    pm25_long = pm25.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=year_columns,
        var_name="Year",
        value_name="pm25_exposure",
    )

    pm25_long = pm25_long.rename(
        columns={
            "Country Name": "country_name",
            "Country Code": "country_code",
            "Year": "year",
        }
    )

    pm25_long["year"] = pm25_long["year"].astype(int)
    pm25_long["country_standardized"] = pm25_long["country_name"].apply(
        standardize_country
    )
    pm25_long["pm25_exposure"] = pd.to_numeric(
        pm25_long["pm25_exposure"], errors="coerce"
    )

    selected_columns = [
        "Country",
        "Year",
        "Gender",
        "Life Expectancy",
        "Infant Mortality Rate",
        "GDP per Capita",
        "Diet Calories Animal Protein",
        "Diet Calories Fat",
    ]

    health_selected = health[selected_columns].copy()

    health_selected = health_selected[
        (health_selected["Year"] >= 2010)
        & (health_selected["Year"] <= 2017)
        & (health_selected["Gender"] == "Both sexes")
    ]

    health_selected = health_selected.rename(
        columns={
            "Country": "country_name_health",
            "Year": "year",
            "Life Expectancy": "life_expectancy",
            "Infant Mortality Rate": "infant_mortality_rate",
            "GDP per Capita": "gdp_per_capita",
            "Diet Calories Animal Protein": "diet_calories_animal_protein",
            "Diet Calories Fat": "diet_calories_fat",
        }
    )

    health_selected["country_standardized"] = health_selected[
        "country_name_health"
    ].apply(standardize_country)

    measure_columns = [
        "life_expectancy",
        "infant_mortality_rate",
        "gdp_per_capita",
        "diet_calories_animal_protein",
        "diet_calories_fat",
    ]

    for col in measure_columns:
        health_selected[col] = pd.to_numeric(health_selected[col], errors="coerce")

    health_selected = health_selected.drop_duplicates(
        subset=["country_standardized", "year"]
    )

    integrated = pm25_long.merge(
        health_selected,
        on=["country_standardized", "year"],
        how="inner",
    )

    integrated = integrated.dropna(subset=["pm25_exposure", "life_expectancy"])

    dim_country = integrated[
        ["country_standardized", "country_code"]
    ].drop_duplicates().reset_index(drop=True)

    dim_country = dim_country.rename(
        columns={"country_standardized": "country_name"}
    )

    dim_country.insert(0, "country_key", range(1, len(dim_country) + 1))

    dim_date = pd.DataFrame({"year": sorted(integrated["year"].unique())})
    dim_date.insert(0, "date_key", range(1, len(dim_date) + 1))
    dim_date["period_label"] = dim_date["year"].astype(str)

    dim_indicator_selection = pd.DataFrame(
        [
            {
                "indicator_name": "PM2.5 exposure",
                "indicator_category": "Environment",
                "source_dataset": "PM2.5 Global Air Pollution 2010-2017",
            },
            {
                "indicator_name": "Life Expectancy",
                "indicator_category": "Health",
                "source_dataset": "Global Health, Nutrition, Mortality and Economic Data",
            },
            {
                "indicator_name": "Infant Mortality Rate",
                "indicator_category": "Mortality",
                "source_dataset": "Global Health, Nutrition, Mortality and Economic Data",
            },
            {
                "indicator_name": "GDP per Capita",
                "indicator_category": "Economy",
                "source_dataset": "Global Health, Nutrition, Mortality and Economic Data",
            },
            {
                "indicator_name": "Diet Calories Animal Protein",
                "indicator_category": "Nutrition",
                "source_dataset": "Global Health, Nutrition, Mortality and Economic Data",
            },
            {
                "indicator_name": "Diet Calories Fat",
                "indicator_category": "Nutrition",
                "source_dataset": "Global Health, Nutrition, Mortality and Economic Data",
            },
        ]
    )

    dim_indicator_selection.insert(
        0, "indicator_key", range(1, len(dim_indicator_selection) + 1)
    )

    fact = integrated.merge(
        dim_country,
        left_on=["country_standardized", "country_code"],
        right_on=["country_name", "country_code"],
        how="left",
    )

    fact = fact.merge(dim_date, on="year", how="left")

    fact_final = fact[
        [
            "country_key",
            "date_key",
            "pm25_exposure",
            "life_expectancy",
            "infant_mortality_rate",
            "gdp_per_capita",
            "diet_calories_animal_protein",
            "diet_calories_fat",
        ]
    ].copy()

    fact_final.insert(0, "fact_id", range(1, len(fact_final) + 1))

    fact_final.to_csv(PROCESSED_DIR / "fact_country_year_indicators.csv", index=False)
    dim_country.to_csv(PROCESSED_DIR / "dim_country.csv", index=False)
    dim_date.to_csv(PROCESSED_DIR / "dim_date.csv", index=False)
    dim_indicator_selection.to_csv(
        PROCESSED_DIR / "dim_indicator_selection.csv", index=False
    )

    report = []
    report.append("DATA QUALITY REPORT")
    report.append("===================")
    report.append(f"PM2.5 rows after long transformation: {len(pm25_long)}")
    report.append(f"Health rows after filtering: {len(health_selected)}")
    report.append(f"Final fact rows: {len(fact_final)}")
    report.append(f"Final countries: {dim_country['country_key'].nunique()}")
    report.append(f"Years: {dim_date['year'].min()}-{dim_date['year'].max()}")
    report.append("")
    report.append("Missing values in final fact table:")
    report.append(str(fact_final.isna().sum()))

    with open(PROCESSED_DIR / "data_quality_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("Pipeline completed successfully.")
    print(f"Fact rows: {len(fact_final)}")
    print(f"Countries: {dim_country['country_key'].nunique()}")
    print(f"Years: {dim_date['year'].min()}-{dim_date['year'].max()}")


if __name__ == "__main__":
    main()