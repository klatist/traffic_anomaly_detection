import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

#Reshape stockholm data
#day, unix time, location, speeds (km/h), flow (cars per hour)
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

#Reshape nashville data
#lane mean:
#day, unix_time, location(previously milemarker), speed (avreage of 4 lanes), flow (avreage of 4 lanes car per hour)
#main model:
#day, unix_time, milemarker, speed (mile per hour), volume(car per 30 sec), occupancy, lane, human_label,crash_record 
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
        #one row per lane
        rename = {}
        for lane in [1,2,3,4]:
            rename[f"lane{lane}_speed"] = f"speed_{lane}"
            rename[f"lane{lane}_occ"] = f"occ_{lane}"
            rename[f"lane{lane}_volume"] = f"volume_{lane}"

        temp = nv.rename(columns=rename)
        out = pd.wide_to_long(temp, stubnames=["speed","volume","occ",],i=["unix_time", "milemarker"], j="lane", sep='_', suffix='\\d+').reset_index()
        
    #switch to km/h 
    if(to_kmh):
        out["speed"] = out["speed"]*1.609344 

    #keep measurements with one minute intervals
    if(to_minute):
        out = out[out["unix_time"] % 60 == 0]

    return out
#make the windows for training
#20 lags 
def makeWindows(dataset, value_cols, otherImportantCols, num_lags, sec_apart, time_col="unix_time"):
    #Sort on milemarker, lane, day + unix_time to get chronological order
    data = dataset.sort_values(otherImportantCols + [time_col]).copy()
    # group by otherImportantCols milemarker, lane, day
    group = data.groupby(otherImportantCols)
    
    # create 20 lags as columns 
    for x in range(1,num_lags+1):
        for col in value_cols:
            data[f"{col}_lag{x}"] = group[col].shift(x)
    
    #starttime is the 20th lag
    data["start_time"] = data["unix_time"].shift(num_lags)

    #check if the window is 20 consecutive lags
    valid_windows = (data["unix_time"]-data["start_time"] == num_lags*sec_apart)

    #remove rows with empty values
    return data[valid_windows].dropna()

#remove windows that is 30 min from crash or human lable
def remove_near_crash(windows, events_to_remove, time_margin=1800):
    keep = windows["unix_time"].apply(lambda t: (abs(events_to_remove - t) >= time_margin).all())
    return windows[keep]

#train the model with correct y
def train_model(X, y):
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            batch_size=256,

            max_iter=50,
            early_stopping=False,
            random_state=42,
        ),
    )

    model.fit(X,y)
    return model

#return prediction of y
def model_prediction(model, X):
    return model.predict(X)

#returns the median speed (mile per hour) for each window
def median_baseline(train_data, windows):
    data = train_data.copy()
    # omvandla till kvart??
    data["time_bin"] = (data["time_of_day"]*4).astype(int) #antal kvartar sen 00:00
    data = data.groupby(["milemarker", "lane", "time_bin"])
    medians = data["speed"].median()
    medians_dict = medians.to_dict()
    #medians = medians.rename(columns={"speed" : "median_pred"})
    # prediction / match 
    time_bins = (windows["time_of_day"]*4).astype(int)
    keys = zip(windows["milemarker"], windows["lane"], time_bins)
    prediction = []
    for k in keys:
        prediction.append(medians_dict.get(k))
    #merged = medians.merge(
       # windows, 
        #on=["milemarker", "lane", "time_bin"],
        #how ="inner"
    #)
    #prediction = merged["median_pred"]
    #index matchning??
    return pd.Series(prediction, index=windows.index)

#returns a column with the previous speeds for each window
def latest_speed_baseline(windows):

    return windows["speed_lag1"]

#return the difference between predicted speed and actual speed, if actual speed > return 0
def anomaly_score(speed, predicted_speed):
    return np.maximum(0, predicted_speed - speed)

# returns list of time stamps that has exceeded alert threshold ?
def get_alerts(max_score, threshold, cooldown=300):
    alerts = []
    prev_alert = None
    for time, score in max_score.sort_index().items():
        if score > threshold:
            if prev_alert is None or time-prev_alert >= cooldown:
                alerts.append(time)
                prev_alert = time
    return alerts

# returns matched crash reports, unmatched and alert timing ? 
def match_alerts(alerts, crash_times, window=600):
    matched, unmatched, timing = 0, 0, []
    remaining_crashes = list(crash_times) # kopiera crash times som en lista så enklare ta bort element
    for alert in alerts:
        close = []
        for crash in remaining_crashes:
            if abs(alert - crash) < window:
                close.append(crash)
        if close:
            closest = min(close, key=lambda crash: abs(alert-crash))
            remaining_crashes.remove(closest)
            matched += 1
            timing.append(alert-closest)
        else:   
            unmatched += 1
    return matched, unmatched, timing

def choose_threshold(max_score, candidates, crash_times, num_mornings, budget=2):
    results = []
    for threshold in candidates:
        alerts = get_alerts(max_score, threshold)
        matched, unmatched, timing = match_alerts(alerts, crash_times)
        results.append({
                        "threshold": threshold,
                        "matched": matched,
                        "unmatched": unmatched,
                        "unmatched_per_morning": unmatched / num_mornings,
                    })
    results = pd.DataFrame(results)
    print(results)
    within_budget = results[results["unmatched_per_morning"] <= budget]
    within_budget.sort_values(by="threshold", ascending=False)
    best = within_budget.loc[within_budget["matched"].idxmax()]

    return best["threshold"]
    
def main():
        # --- Hämta Nashville ---
    url = "https://media.githubusercontent.com/media/acoursey3/freeway-anomaly-data/refs/heads/main/nashville_freeway_anomaly.csv"
    nv = pd.read_csv(url)
    # --- Kontroll ---
    #print(nv.shape)
    #print(nv.head())

    # --- Hämta Stockholm ---
    sthlm = pd.read_csv("mcs_1159_1162_oct2018.csv", parse_dates=["date"])

    # --- Split crash times och label times
    crash_times = nv.loc[nv['crash_record'] == 1, "unix_time"].unique()
    #print(len(crash_times))
    label_times = nv.loc[nv['human_label'] == 1, "unix_time"].unique()
    #print(len(label_times))

    # --- Split up to days
    days = sorted(nv["day"].unique())
    train_days = days[:12]
    eval_days = days[12:16]
    test_days = days[16:20]

    eval_crash_times = nv.loc[(nv["crash_record"] == 1) & (nv["day"].isin(eval_days)), "unix_time"].unique()
    test_crash_times = nv.loc[(nv["crash_record"] == 1) & (nv["day"].isin(test_days)), "unix_time"].unique()

    main_nashville = reshapeNashville(nv)
    #print(main_nashville.head())
    transfer_nashville = reshapeNashville(nv, lane_mean=True, to_kmh=True, to_minute =True)
    #print(transfer_nashville.head())

    windows_nashville = makeWindows(main_nashville, ["speed", "volume", "occ"], ["milemarker", "lane", "day"], num_lags=20, sec_apart=30)
    local_time= pd.to_datetime(windows_nashville["unix_time"], unit="s", utc=True).dt.tz_convert("America/Chicago")
    windows_nashville["time_of_day"] = local_time.dt.hour + local_time.dt.minute / 60 + local_time.dt.second / 3600
    train_windows = windows_nashville[windows_nashville["day"].isin(train_days)]
    eval_windows = windows_nashville[windows_nashville["day"].isin(eval_days)]
    test_windows = windows_nashville[windows_nashville["day"].isin(test_days)]
    # remove windows near crashes from train windows
    #print(windows_nashville.shape) # ska va högst 3 920 grupper × 940 fönster ≈ 3,7 miljoner
    #check om det finns några null värden, ska inte finnas
    #print(windows_nashville.isna().sum().sum()) 
    #check för fönsterlängd, ska va 600
    #print((windows_nashville["unix_time"] - windows_nashville["start_time"]).unique())
    events = np.concatenate([crash_times, label_times])
    #print(len(train_windows))
    train = remove_near_crash(train_windows, events)
    train_small = train.head(20)
    train_sample = train.sample(n=100000, random_state=42)
    #print(len(train))
    print(train[["unix_time", "speed", "speed_lag1", "speed_lag2", "speed_lag3"]].head())
    print(windows_nashville["time_of_day"].head())

    # dela upp windows data till x och y för modell
    input_cols = ["time_of_day"] # lags-kolumner + time of day?
    for col in windows_nashville.columns:
        if "lag" in col:
            input_cols.append(col)

    X_train, y_train = train_sample[input_cols], train_sample["speed"]
    X_eval, y_eval = eval_windows[input_cols], eval_windows["speed"]
    X_test, y_test = test_windows[input_cols], test_windows["speed"]

    # Model 
    model = train_model(X_train, y_train)
    eval_windows["model_pred"] = model_prediction(model, X_eval)
    test_windows["model_pred"] = model_prediction(model, X_test)

    # Baseline: latest speed
    eval_windows["latest_pred"] = latest_speed_baseline(eval_windows)
    test_windows["latest_pred"] = latest_speed_baseline(test_windows)

    # Baseline: median speed
    eval_windows["median_pred"] = median_baseline(train, eval_windows)
    test_windows["median_pred"] = median_baseline(train,test_windows)
    #print(eval_windows["median_pred"].head(20))


    #mean absolute error jämför model prediction med y_eval o y_test
    # anomaly score grej :)
    eval_windows["model_score"] = anomaly_score(y_eval, eval_windows["model_pred"])
    eval_windows["latest_score"] = anomaly_score(y_eval, eval_windows["latest_pred"])
    eval_windows["median_score"] = anomaly_score(y_eval, eval_windows["median_pred"])

    #print("Mean absolute error median: ", mean_abso[lute_error(y_, "latest_score", "median_score"]eval, eval_windows["median_pre, axis=0d"]))
    # välj ut sample från train
 #för att ha mindre ?
    eval_windows[["model_score", "latest_score", "median_score"]].describe()
    
    max_score_model = eval_windows.groupby("unix_time")["model_score"].max()
    max_score_latest = eval_windows.groupby("unix_time")["latest_score"].max()
    max_score_median = eval_windows.groupby("unix_time")["median_score"].max()

    #score_quartile = np.quantile(eval_windows[["max_score", "latest_score", "median_score"]], np.linspace(0.99, 0.9999, 20), axis=0)   
    
    #print(score_quartile)
    quantiles =  np.linspace(0.99, 0.9999, 20)
    threshold_candidates_model = np.quantile(max_score_model, quantiles)
    threshold_candidates_latest = np.quantile(max_score_latest, quantiles) 
    threshold_candidates_median = np.quantile(max_score_median, np.linspace(0.7, 0.9999, 20)) 
    print(threshold_candidates_median)

    threshold_model = choose_threshold(max_score_model, threshold_candidates_model, eval_crash_times, len(eval_days))
    threshold_latest = choose_threshold(max_score_latest, threshold_candidates_latest, eval_crash_times, len(eval_days))
    threshold_median = choose_threshold(max_score_median, threshold_candidates_median, eval_crash_times, len(eval_days))

    print("model threshold: ", threshold_model)
    print("latest speed threshold: ", threshold_latest)
    print("median threshold: ", threshold_median)

main()
