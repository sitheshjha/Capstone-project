# change the high threshold value if u dont want drift becuase the the drift acc is 4 after 
#excuting if u change it to 7 then system will be stable now it is set to 1 so it can detect drift
def make_decision(drift_results, high_threshold=1, moderate_threshold=1):

    high = 0
    moderate = 0

    for p_value in drift_results.values():

        if p_value < 0.05:      # 🔥 increased sensitivity
            high += 1
        elif p_value < 0.1:
            moderate += 1

    if high >= high_threshold:
        decision = "RETRAIN"
    elif moderate >= moderate_threshold:
        decision = "ALERT"
    else:
        decision = "STABLE"

    return decision, high, moderate