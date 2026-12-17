"""SC8 labels and event-aligned FastPUPPI samples."""

import awkward as ak
import numpy as np
import uproot


def split_labels(jets, labels, keep_labels=None):
    raw = jets["sc8_label"]
    if raw.ndim == 2:
        if not ak.all(ak.num(raw, axis=1) == 1):
            raise ValueError("Expected one sc8_label per jet")
        raw = ak.firsts(raw)
    ids = np.array([labels.get(name, -1) for name in ak.to_list(raw)], dtype=np.int32)
    keep = ids >= 0 if keep_labels is None else np.isin(ids, [labels[k] for k in keep_labels])
    jets = jets[keep]
    jets["class_label"] = ids[keep]
    truth = ak.nan_to_num(jets["jet_genmatch_pt"], nan=0, posinf=0, neginf=0)
    jets["target_pt_phys"] = truth
    jets["target_pt"] = np.clip(truth / jets["jet_pt_phys"], 0.3, 2)
    return jets


def group_labels(ids, source, groups):
    """Map stored labels to model columns. Unselected labels get -1."""
    # Reserve the final entry for unknown jets stored with ID -1.
    mapping = np.full(max(source.values()) + 2, -1, dtype=np.int32)
    for index, names in enumerate(groups.values()):
        for name in names:
            if name not in source:
                raise ValueError(f"Missing SC8 label {name}")
            if mapping[source[name]] != -1:
                raise ValueError(f"Duplicate SC8 class assignment for {name}")
            mapping[source[name]] = index
    return mapping[ids]


EVENT_KEYS = ["run", "lumi", "event"]


def _keys(tree):
    ids = tree.arrays(EVENT_KEYS, library="np", how=dict)
    return np.rec.fromarrays([ids[k].astype(np.uint64) for k in EVENT_KEYS], names=EVENT_KEYS)


def event_batches(files, tree, fields, sample):
    """Keep complete events, including those without a selected jet, for rate measurements."""
    size = sample.get("events_per_chunk", 10000)
    event_fields = None
    if sample.get("name") == "MinBias":
        event_fields = EVENT_KEYS
    elif sample.get("name") == "XtoHH":
        event_fields = EVENT_KEYS + ["GenPart_eta", "GenPart_phi", "GenPart_mass", "GenPart_pdgId",
                                     "GenJetAK8_eta", "GenJetAK8_phi", "GenJetAK8_pt", "GenJetAK8_mass"]
    for source_id, filename in enumerate(files):
        with uproot.open(filename) as root:
            jets = root[tree]
            events = root[sample.get("event_tree", "outnanoSC8/Events")]
            event_ids, jet_ids = _keys(events), _keys(jets)
            order = np.argsort(event_ids)
            sorted_ids = event_ids[order]
            if np.any(sorted_ids[1:] == sorted_ids[:-1]):
                raise ValueError(f"Duplicate events in {filename}")
            positions = np.searchsorted(sorted_ids, jet_ids)
            if np.any(positions == len(order)) or np.any(sorted_ids[positions] != jet_ids):
                raise ValueError(f"Missing event for a jet in {filename}")
            rows = order[positions]
            if np.any(rows[1:] < rows[:-1]):
                raise ValueError(f"Jets must follow event order in {filename}")
            for start in range(0, len(order), size):
                stop = min(start + size, len(order))
                first, last = np.searchsorted(rows, [start, stop])
                records = events.arrays(filter_name=event_fields, entry_start=start, entry_stop=stop, how=dict)
                data = jets.arrays(filter_name=fields + EVENT_KEYS, entry_start=int(first),
                                   entry_stop=int(last), how=dict)
                records["source_id"] = np.full(stop - start, source_id, dtype=np.int64)
                data["source_id"] = np.full(last - first, source_id, dtype=np.int64)
                yield data, records
