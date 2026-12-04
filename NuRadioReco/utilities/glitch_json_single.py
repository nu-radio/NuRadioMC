import numpy as np 

def get_rolling_zero_crossings(timestamp, ts, bin_size):

    timestamp = np.asarray(timestamp)
    ts = np.asarray(ts)

    # Sort by event ID
    order = np.argsort(timestamp)
    timestamp = timestamp[order]
    ts = ts[order]

    rolling_avg = np.array([
        np.mean(ts[start:start + bin_size])
        for start in range(len(ts) - bin_size + 1)
    ])

    center = (bin_size - 1) / 2

    rolling_timestamps = np.array([
        timestamp[int(start + center)]
        for start in range(len(ts) - bin_size + 1)
    ])

    zero_crossings = []

    for i in range(len(rolling_avg) - 1):

        y1 = rolling_avg[i]
        y2 = rolling_avg[i + 1]

        x1 = rolling_timestamps[i]
        x2 = rolling_timestamps[i + 1]

        if not np.isfinite(y1) or not np.isfinite(y2):
            continue

        # Exactly zero
        if y1 == 0:
            zero_crossings.append(x1)

        # Sign change
        elif y1 * y2 < 0:

            # Linear interpolation between the two points
            x_zero = (
                x1
                - y1 * (x2 - x1) / (y2 - y1)
            )

            zero_crossings.append(x_zero)

    return (
        np.asarray(zero_crossings),
        rolling_timestamps,
        rolling_avg,
    )


def find_transition_widths(
    rolling_timestamps,
    rolling_avg,
    zero_crossings,
    bin_size
):
    rolling_timestamps = np.asarray(rolling_timestamps)
    rolling_avg = np.asarray(rolling_avg)
    zero_crossings = np.asarray(zero_crossings)
    
    derivative = np.gradient(
        rolling_avg,
        rolling_timestamps
    )
    
    threshold = np.sqrt(np.mean(derivative**2))
    results = []
    
    for zero_crossing in zero_crossings:
        search_left = zero_crossing - bin_size / 2
        search_right = zero_crossing + bin_size / 2

        search_mask = (
            (rolling_timestamps >= search_left) &
            (rolling_timestamps <= search_right)
        )

        indices = np.where(search_mask)[0]

        if len(indices) < 2:
            continue

        local_derivative = derivative[indices]

        peak_local_index = np.argmax(
            np.abs(local_derivative)
        )

        peak_index = indices[peak_local_index]

        peak_value = derivative[peak_index]
        peak_abs = np.abs(peak_value)

        if peak_abs <= threshold:
            left_edge = zero_crossing - bin_size / 2
            right_edge = zero_crossing + bin_size / 2

            results.append({
                "zero_crossing": zero_crossing,
                "peak_event": rolling_timestamps[peak_index],
                "peak_derivative": peak_value,
                "threshold": threshold,
                "left_edge": left_edge,
                "right_edge": right_edge,
                "width": bin_size,
                "detected": False,
            })

            continue
        
        above_threshold = (
            np.abs(local_derivative) > threshold
        )

        # Position of peak within local array
        peak_pos = peak_local_index

        # Search left
        left_pos = peak_pos

        while (
            left_pos > 0
            and above_threshold[left_pos - 1]
        ):
            left_pos -= 1

        # Search right
        right_pos = peak_pos

        while (
            right_pos < len(above_threshold) - 1
            and above_threshold[right_pos + 1]
        ):
            right_pos += 1

        left_edge = rolling_timestamps[indices[left_pos]]
        right_edge = rolling_timestamps[indices[right_pos]]

        if zero_crossing < left_edge:
            left_edge = zero_crossing

        if zero_crossing > right_edge:
            right_edge = zero_crossing

        width = right_edge - left_edge

        if width < bin_size:
            deficit = bin_size - width
            expand_left = deficit // 2
            expand_right = deficit - expand_left
            left_edge -= expand_left
            right_edge += expand_right

        results.append({
            "zero_crossing": zero_crossing,
            "peak_event": rolling_timestamps[peak_index],
            "peak_derivative": peak_value,
            "threshold": threshold,
            "left_edge": left_edge,
            "right_edge": right_edge,
            "width": width,
            "detected": True,
        })

    return results, derivative, threshold

def classify_events(
    timestamps,
    rolling_timestamps,
    rolling_avg,
    results,
):
    classifications = {}
    
    transition_mask = np.zeros(len(timestamps), dtype=bool)

    for result in results:

        left_edge = result["left_edge"]
        right_edge = result["right_edge"]

        if not (
            np.isfinite(left_edge)
            and np.isfinite(right_edge)
        ):
            continue

        transition_mask |= (
            (timestamps >= left_edge)
            & (timestamps <= right_edge)
        )
    
    rolling_avg_for_timestamps = np.interp(
        timestamps,
        rolling_timestamps,
        rolling_avg,
    )
    
    for i, timestamp in enumerate(timestamps):

        if transition_mask[i]:
            classifications[timestamp] = "transition"

        elif rolling_avg_for_timestamps[i] > 0:
            classifications[timestamp] = "glitch"

        elif rolling_avg_for_timestamps[i] < 0:
            classifications[timestamp] = "non-glitch"

        else:
            classifications[timestamp] = "transition"

    return classifications

def get_classifications(timestamps, ts):
    """Return the glitch classifications given a glitch distribution over time

    Parameters
    ----------
    ts : list
        Glitch TS values obtained from NuRadioReco.modules.RNO_G.channelGlitchDetector.py
    timestamps : list
        List of associated timestamps

    Returns
    -------
    classification : list
        A list of timestamp ranges with associated classification ("glitch", "non-glitch", "transition")
        timestamp range: dict with "start" (first timestamp of classification), "end" (last timestamp of a classification) and "classification"
    """
    
    bin_size = 20
    
    if (len(timestamps) != len(ts)):
        raise ValueError(
            f"timestamps and ts must have the same length, "
            f"got {len(timestamps)} and {len(ts)}"
        )

    if (len(timestamps) < bin_size or len(ts) < bin_size):
        raise ValueError(
            f"timestamps and ts must each contain at least {bin_size} "
            f"elements, got {len(timestamps)} and {len(ts)}"
        )

    zero_crossings, rolling_timestamps, rolling_avg = get_rolling_zero_crossings(timestamps,ts,bin_size)

    results, derivative, threshold = find_transition_widths(
                            rolling_timestamps,
                            rolling_avg,
                            zero_crossings,
                            bin_size
                        )

    classifications = classify_events(timestamps, rolling_timestamps, rolling_avg, results)

    classification_ranges = []

    timestamps_sorted = np.sort(timestamps)

    start_timestamp = timestamps_sorted[0]
    previous_timestamp = start_timestamp
    current_label = classifications[start_timestamp]

    for timestamp in timestamps_sorted[1:]:
        label = classifications[timestamp]

        if label != current_label:
            classification_ranges.append({
                "start": start_timestamp,
                "end": previous_timestamp,
                "classification": current_label})

            start_timestamp = timestamp
            current_label = label

        previous_timestamp = timestamp

    classification_ranges.append({
        "start": start_timestamp,
        "end": previous_timestamp,
        "classification": current_label})

    return classification_ranges



import pickle

file = "/data/i3store/users/avijai/force_glitch_ts_all_1111_11_21/run683.pkl"
with open(file, "rb") as f:
    glitch_ts_all = pickle.load(f)
    channel_id = 0
    timestamps = []
    ts = []

    for timestamp in sorted(glitch_ts_all):
        if channel_id not in glitch_ts_all[timestamp]:
            continue
        value = glitch_ts_all[timestamp][channel_id]
        timestamps.append(timestamp)
        ts.append(value)

    classifications = get_classifications(timestamps, ts)
    print(classifications)
