import pandas as pd

# --- Reshape data 
def reshapeStockholm(sthlm):
    out = pd.DataFrame()
    # extract day??
    out["day"] = sthlm["date"].dt.date
    # convert to unix time
    datum = pd.to_datetime(sthlm["date"]).dt.tz_localize("Europe/Stockholm")
    out["unix_time"] = (datum - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")

    out["location"] = sthlm["fk_id"]

    out["speeds"] = sthlm["speed"] * 3.6 #m/s to km/h

    out["flow"] = sthlm["flow"] 

    return out


def reshapeNashville(nv, lane_mean=False, to_kmh=False, to_minute=False):
    if(lane_mean):
        # Transfer model
        #Mean speed and flow for all 4 lanes. 
        speeds = []
        volumes = []
        for lane in [1,2,3,4]:
            speeds.append(f"lane{lane}_speed")
            volumes.append(f"lane{lane}_volume")

        out = nv[["day", "unix_time", "milemarker"]].copy()
        out.columns = ["day", "unix_time", "location"]
        out["speed"] = nv[speeds].mean(axis=1)
        out["flow"] = nv[volumes].mean(axis=1) * 120 # vehicles per 30s -> vehicles per hour
        
    else:
        # Main model
        rename = {}
        for lane in [1,2,3,4]:
            rename[f"lane{lane}_speed"] = f"speed_{lane}"
            rename[f"lane{lane}_occ"] = f"occ_{lane}"
            rename[f"lane{lane}_volume"] = f"volume_{lane}"

        temp = nv.rename(columns=rename)
        #One row per lane 
        out = pd.wide_to_long(temp, stubnames=["speed","volume","occ",],i=["unix_time", "milemarker"], j="lane", sep='_', suffix='\\d+').reset_index()
        
    #switch to km/h 
    if(to_kmh):
        out["speed"] = out["speed"]*1.609344 

    #keep measurements with one minute intervals
    if(to_minute):
        out = out[out["unix_time"] % 60 == 0]

    return out

def makeWindows(dataset, value_cols, otherImportantCols, num_lags, sec_apart, time_col="unix_time"):
    # sortera till rätt ordning?? 
    data = dataset.sort_values(otherImportantCols + [time_col]).copy()
    # group by otherImportantCols? 
    group = data.groupby(otherImportantCols)
    # create lags
    for x in range(1,num_lags+1):
        for col in value_cols:
            data[f"{col}_lag{x}"] = group[col].shift(x)
        # magic happens
    data["start_time"] = data["unix_time"].shift(num_lags)
    #kontroll att fönster är sammanhängande?? 
    # ta bort rader med missing values och gaps
    validWindows = (data["unix_time"]-data["start_time"] == num_lags*sec_apart)
    
    return data[validWindows].dropna()
    
def main():
        # --- Hämta Nashville ---
    url = "https://media.githubusercontent.com/media/acoursey3/freeway-anomaly-data/refs/heads/main/nashville_freeway_anomaly.csv"
    nv = pd.read_csv(url)
    # --- Kontroll ---
    print(nv.shape)
    print(nv.head())

    # --- Hämta Stockholm ---
    sthlm = pd.read_csv("mcs_1159_1162_oct2018.csv", parse_dates=["date"])

    # --- Split crash times och label times
    crash_times = nv.loc[nv['crash_record'] == 1, "unix_time"].unique()
    print(len(crash_times))
    label_times = nv.loc[nv['human_label'] == 1, "unix_time"].unique()
    print(len(label_times))

    # --- Split up to days
    days = sorted(nv["day"].unique())
    train_days = days[:12]
    eval_days = days[12:16]
    test_days = days[16:20]
    main_nashville = reshapeNashville(nv)
    print(main_nashville.head())
    transfer_nashville = reshapeNashville(nv, lane_mean=True, to_kmh=True, to_minute =True)
    print(transfer_nashville.head())

main()
