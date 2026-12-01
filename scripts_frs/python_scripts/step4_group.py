from obspy import Stream, read
# day_directory() resolves either archive layout (YYYYMMDD/ or YYYY/DDD/),
# so this script finds waveforms on both work-lumidas-1 and Glados.
from seiscamp.data import day_directory
import os
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from glob import glob
import os
import networkx as nx
from networkx.algorithms.components import *
import matplotlib.pyplot as plt
import sys

# Settings come from the environment (set by the run scripts), so the same
# file runs on work-lumidas-1 and on Glados. Nothing here reads sys.argv:
# the command line is parsed in main(), which keeps this module importable
# by the tests.
wf_dir = os.environ.get("SEISCAMP_WF_DIR", "/mnt/cmc3")
doplot = os.environ.get("SEISCAMP_PLOT", "") not in ("", "0", "false")
dowrite = True
output_dir = os.environ.get(
    "SEISCAMP_DET_TIMES",
    os.path.expanduser("~/seismo-pyscamp/scripts_frs/detections_times"))
# Station code of the detections file being processed. Set by main(); the
# waveform helpers below (get_day_stream, get_window) read it.
sta = None

def merge_intervals(intervals):
    """
    A simple algorithm can be used:
    1. Sort the intervals in increasing order
    2. Push the first interval on the stack
    3. Iterate through intervals and for each one compare current interval
       with the top of the stack and:
       A. If current interval does not overlap, push on to stack
       B. If current interval does overlap, merge both intervals in to one
          and push on to stack
    4. At the end return stack
    https://codereview.stackexchange.com/questions/69242/merging-overlapping-intervals
    """
    sorted_by_lower_bound = sorted(intervals, key=lambda tup: tup[0])
    merged = []

    for higher in sorted_by_lower_bound:
        if not merged:
            merged.append(higher)
        else:
            lower = merged[-1]
            # test for intersection between lower and higher:
            # we know via sorting that lower[0] <= higher[0]
            if higher[0] <= lower[1]:
                upper_bound = max(lower[1], higher[1])
                merged[-1] = np.array([lower[0], upper_bound])  # replace by merged interval
            else:
                merged.append(higher)
    # reshape keeps the (n, 2) shape when there are no intervals: np.array([])
    # would be 1-D and merged[:, 0] would raise IndexError.
    return np.array(merged, dtype=float).reshape(-1, 2)

def idx_to_windows(idx1, idx2, tol=10):
    """
    Combine indices from peak detection into unique, merged windows.
    :param tol: Tolerance in samples before and after peak to merge
    """
    allidx = np.hstack((idx1, idx2))

    # Find unique intervals for all window pairs
    x = allidx - tol
    y = allidx + tol
    intervals = np.array((x, y)).T
    return merge_intervals(intervals)

def window_event_times(ts, lb, ub):
    """
    Representative event time of each merged window: the detection time closest to the window centre.
    :param ts: Detection timestamps (s, sub-second), each lying inside one of the windows
    :param lb, ub: Sorted, disjoint window bounds from idx_to_windows
    """
    ts = np.asarray(ts, dtype=float)
    win = np.searchsorted(lb, ts, side="right") - 1
    dist = np.abs(ts - 0.5 * (lb[win] + ub[win]))
    order = np.lexsort((dist, win))
    _, first = np.unique(win[order], return_index=True)
    tevent = np.full(len(lb), np.nan)
    tevent[win[order][first]] = ts[order][first]
    return tevent

def aligned_event_times(trace_starts, tevent, shifts):
    """
    Event time of each family member, refined by the alignment shifts.

    align_traces matches sample n of trace k with sample n + shifts[k] of its master, so
    trace_starts - shifts is the same waveform phase in every member. That phase is placed
    at the family-median offset of the detection times, so members whose alignment agrees
    with their detection are reported exactly at their detection time.
    :param trace_starts: Start timestamps (s) of the traces passed to align_traces
    :param tevent: Window event timestamps (s) from window_event_times
    :param shifts: Shifts (s) returned by align_traces
    """
    anchor = np.asarray(trace_starts, dtype=float) - np.asarray(shifts, dtype=float)
    return anchor + np.median(np.asarray(tevent, dtype=float) - anchor)

def extract(input_csv):
    """
    Read a combined detections table and group its detection windows into families.

    :type input_csv: str
    :param input_csv: Path to a ``*_COMBINED_*_detections.csv`` file from step 3.
    :return: ``(df, dfref, groups)``: the pairs with their window ids, one row per
        merged window (bounds and event time), and the families as networkx graphs.
        A table with no detections (header only) returns empty tables and no
        groups, so step 4 writes a header-only times file instead of failing.
    """
    df = pd.read_csv(input_csv)

    if len(df) == 0:
        # step3_combine keeps only detections found on the N, E and Z
        # components within 2 s of each other; when none match it writes a
        # header-only table (quiet days, or one noisy component).
        print("No detections in this table: nothing to group.")
        dfref = pd.DataFrame(columns=["lb", "ub", "window_id", "tub", "tlb", "tevent"])
        return df, dfref, []

    # Add timestamps (keep sub-second precision: time1/time2 are envelope-stack peaks)
    ts1 = np.array([UTCDateTime(t).timestamp for t in df.time1.values])
    ts2 = np.array([UTCDateTime(t).timestamp for t in df.time2.values])
    df["timestamp1"] = ts1
    df["timestamp2"] = ts2

    # Get unique windows
    tol = 1.0
    merged = idx_to_windows(ts1, ts2, tol=tol)
    lb = merged[:,0]
    ub = merged[:,1]
    dfref = pd.DataFrame({"lb": lb, "ub": ub, "window_id": np.array(range(merged.shape[0]))})
    dfref.drop_duplicates()

    # Find window id for first indices of pairs
    i, j = np.where((ts1[:, None] >= lb) & (ts1[:, None] <= ub))

    dfw = pd.DataFrame(
        np.column_stack([df.iloc[i], dfref.iloc[j]]),
        columns=df.columns.append(pd.Index(data=["lb1", "ub1", "win_id_1"]))
    )

    # Find window id for second indices of pairs
    i, j = np.where((ts2[:, None] >= lb) & (ts2[:, None] <= ub))

    df = pd.DataFrame(
        np.column_stack([dfw.iloc[i], dfref.iloc[j]]),
        columns=dfw.columns.append(pd.Index(data=["lb2", "ub2", "win_id_2"]))
    )

    # Remove bounds from df
    df = df.drop(columns=["lb1", "ub1", "lb2", "ub2"])

    # Fix dtypes
    df["mpval"] = df["mpval"].astype(float)
    df["prominence"] = df["prominence"].astype(float)
    df["peak_std_sec"] = df["peak_std_sec"].astype(float)
    df["win_id_1"] = df["win_id_1"].astype(int)
    df["win_id_2"] = df["win_id_2"].astype(int)
    df["timestamp1"] = df["timestamp1"].astype(float)
    df["timestamp2"] = df["timestamp2"].astype(float)

    # Add time to dfref
    tub = [UTCDateTime(i) for i in ub]
    tlb = [UTCDateTime(i) for i in lb]
    dfref["tub"] = tub
    dfref["tlb"] = tlb
    dfref["tevent"] = window_event_times(np.hstack((ts1, ts2)), lb, ub)

    # from collections import Counter
    # ids = np.hstack((df.win_id_1.values, df.win_id_2.values))
    # values, counts = np.unique(ids, return_counts=True)
    # print(sorted(zip(values, counts), key=lambda x: x[1], reverse=True))

    # GROUPS USING NETWORKX
    G = nx.Graph()
    subset = df[["win_id_1", "win_id_2", "mpval"]]
    edgelist = [tuple(x) for x in subset.to_numpy()]
    G.add_weighted_edges_from(edgelist)
    #print(is_connected(G))
    print(f"Number of connected components: {number_connected_components(G)}")

    groups = [G.subgraph(c).copy() for c in nx.connected_components(G)]

    return df, dfref, groups


# ---------------------------------------------------------------------------
# Waveform access: read each station-day ONCE, slice windows in memory.
#
# The original loop called obspy.read(file, starttime, endtime) twice per
# detection. ObsPy's SAC reader has to read the whole daily file (172 MB at
# 500 Hz) before trimming, so a station with 20,000 detections re-read
# ~7 TB over NFS and step 4 took hours. The caches below hold the raw,
# unfiltered day Stream (all components) and the per-day station count;
# each window is a copy of a slice, so the in-place detrend/filter never
# touches the cached data. Day boundaries behave as before: a window is cut
# from the day that contains its start time only.
# ---------------------------------------------------------------------------
_day_stream_cache = {}   # "YYYYMMDD" -> raw obspy Stream of this station's files
_day_nsta_cache = {}     # "YYYYMMDD" -> number of stations with a Z file that day


def get_day_stream(t):
    """
    Return the raw (unfiltered) Stream of all components of station ``sta``
    for the day containing time ``t``, reading the daily files only once.

    :type t: :class:`~obspy.core.utcdatetime.UTCDateTime`
    :param t: Any time within the wanted day (UTC).
    :rtype: :class:`~obspy.core.stream.Stream`
    """
    key = t.strftime("%Y%m%d")
    if key not in _day_stream_cache:
        pattern = os.path.join(day_directory(wf_dir, t), "*%s*" % sta)
        print(f"Reading day {key} for {sta} once: {pattern}")
        _day_stream_cache[key] = read(pattern)
    return _day_stream_cache[key]


def get_window(t1, t2, channel="*"):
    """
    Cut a window [t1, t2] of station ``sta`` out of the cached day Stream.

    Returns an independent copy, so callers may detrend/filter in place.
    ``nearest_sample=True`` matches what ``read(..., starttime, endtime)``
    did in the original code.

    :type t1: :class:`~obspy.core.utcdatetime.UTCDateTime`
    :param t1: Window start (UTC).
    :type t2: :class:`~obspy.core.utcdatetime.UTCDateTime`
    :param t2: Window end (UTC).
    :type channel: str
    :param channel: ObsPy channel glob, e.g. ``"*Z"`` for vertical only.
    :rtype: :class:`~obspy.core.stream.Stream`
    """
    st = get_day_stream(t1).select(channel=channel)
    return st.slice(t1, t2, nearest_sample=True).copy()


def stations_available(t):
    """
    Number of stations with a vertical-component file on the day of ``t``
    (counted once per day and cached).

    :type t: :class:`~obspy.core.utcdatetime.UTCDateTime`
    :rtype: int
    """
    key = t.strftime("%Y%m%d")
    if key not in _day_nsta_cache:
        _day_nsta_cache[key] = len(glob(os.path.join(day_directory(wf_dir, t), "*Z*")))
    return _day_nsta_cache[key]


def plot_3comps(stream, savefile=None):
    stn = stream.select(channel="*N").sort(keys=['starttime'])
    ste = stream.select(channel="*E").sort(keys=["starttime"])
    stz = stream.select(channel="*Z").sort(keys=["starttime"])
    nrows = np.min([len(stn), len(ste), len(stz), 20])
    if nrows == 0:
        return
    fig, axs = plt.subplots(nrows, 3, figsize=(16, 5*nrows), squeeze=False)
    for k in range(nrows):
        axs[k][0].plot(stn[k].times("matplotlib"), stn[k].data, "k")
        axs[k][1].plot(ste[k].times("matplotlib"), ste[k].data, "k")
        axs[k][2].plot(stz[k].times("matplotlib"), stz[k].data, "k")
        axs[k][1].set_title(stn[k].stats.starttime)
    fig.autofmt_xdate()
    if savefile:
        plt.savefig(savefile, format="PNG")
    plt.close()

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def main():
    from eqcorrscan.utils.stacking import align_traces

    # `sta` is module-level because get_day_stream() and get_window() use it.
    global sta

    input_dir = os.path.split(sys.argv[1])[0]
    input_csv = os.path.split(sys.argv[1])[1]
    output_file = input_csv.replace("detections.csv", "times.csv")
    sta = input_csv.split("_")[2]
    print(f"Station {sta}\ninput CSV: {input_csv}\nInput dir: {input_dir}\nOutput files: {output_file}\nOutput dir: {output_dir} ")

    # First read csv and get groups
    df, dfref, groups = extract(os.path.join(input_dir, input_csv))

    # Now plot/write groups

    if dowrite:
        print("Opening output file: %s" % os.path.join(output_dir, output_file))
        fout = open(os.path.join(output_dir, output_file), "w")
        fout.write("timeUTC,max_amplitude,stations_available,group_id\n")

    for i, group in enumerate(sorted(groups, key=len, reverse=True)):
        print(f"Number of nodes: {len(group.nodes)}")

        # Align traces
        trace_list = []
        node_list = []
        for node in group.nodes:
            t1 = dfref.loc[dfref.window_id == node].tlb.values[0] - 4
            t2 = dfref.loc[dfref.window_id == node].tub.values[0] + 4
            #print(f"{t1}, {t2}, {t2-t1}")
            # vertical component, +/- 4 s padding, for the alignment step
            tmp = get_window(t1, t2, channel="*Z")[0]
            tmp.detrend()
            tmp.filter("highpass", freq=2)
            tmp.filter("lowpass", freq=10)
            #tmp.plot()
            trace_list.append(tmp)
            node_list.append(node)
        # shift_len is in samples: allow +/- 4 s at the raw files' actual sampling rate
        shifts, ccs = align_traces(trace_list, shift_len=int(4. * trace_list[0].stats.sampling_rate), master=False, positive=False, plot=False)

        # Event times: window detection times, made consistent across the family by the alignment
        trace_starts = [tr.stats.starttime.timestamp for tr in trace_list]
        tevents = [dfref.loc[dfref.window_id == node].tevent.values[0] for node in node_list]
        tevents = aligned_event_times(trace_starts, tevents, shifts)

        stream = Stream()
        for node, shift, tevent in zip(node_list, shifts, tevents):
            # t1 only positions the 6 s waveform window used for the amplitude
            # and the plots. The time WRITTEN to the catalogue is tevent.
            t1 = dfref.loc[dfref.window_id == node].tlb.values[0] - shift
            t2 = t1 + 6
            # all components of the aligned 6 s window
            tmp = get_window(t1, t2)
            tmp.detrend()
            tmp.filter("highpass", freq=2)
    #        tmp.filter("lowpass", freq=10)
            #tmp.plot()
            stream += tmp

            if dowrite:
                nsta = stations_available(t1)
                maxamp = np.max(np.abs(tmp.max()))
                # %.0f rounded these m/s amplitudes (~1e-9) to a column of zeros
                fout.write("%s,%.6g,%d,%d\n" % (UTCDateTime(tevent).strftime("%Y-%m-%dT%H:%M:%S.%f"),maxamp,nsta,i))

        print(f"Group {i}: wrote {len(node_list)} members")

        if doplot:
            num_nodes = len(node_list)
            plotfile = os.path.join(output_dir, "plot_group%03d_%dnodes.png" % (i, num_nodes))
            plot_3comps(stream, savefile=plotfile)

    if dowrite:
        fout.close()
        print("Closed file")


if __name__ == "__main__":
    main()
