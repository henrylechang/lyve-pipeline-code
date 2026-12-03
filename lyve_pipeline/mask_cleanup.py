"""Auditable physical-unit cleanup of a boundary-clipped ilastik mask."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops, perimeter_crofton
from skimage.morphology import isotropic_closing

DEFAULTS = dict(enabled=False, large_area_um2=500., min_area_um2=20.,
    max_distance_um=50., round_min_circularity=.70, round_max_eccentricity=.80,
    round_min_solidity=.80, closing_radius_um=2., max_hole_area_um2=200.,
    small_round_max_area_um2=0., small_round_max_eccentricity=.90,
    small_round_min_solidity=.50)


def validate_settings(given):
    if not isinstance(given, dict) or set(given)-set(DEFAULTS):
        raise ValueError('Unknown cleanup setting')
    cfg = DEFAULTS | given
    if type(cfg['enabled']) is not bool:
        raise ValueError('cleanup.enabled must be true or false')
    for key,value in cfg.items():
        if key == 'enabled': continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'Invalid cleanup.{key}')
    for key in ['round_min_circularity','round_max_eccentricity','round_min_solidity',
                'small_round_max_eccentricity','small_round_min_solidity']:
        if cfg[key] > 1: raise ValueError(f'cleanup.{key} must be between 0 and 1')
    if cfg['large_area_um2'] <= 0 or cfg['min_area_um2'] > cfg['large_area_um2']:
        raise ValueError('Cleanup requires a positive large-object area, at least the speck threshold')
    return cfg


def clean_mask(raw, roi, px, settings):
    cfg = validate_settings(settings)
    if raw.ndim != 2 or raw.shape != roi.shape or not np.isfinite(px) or px <= 0:
        raise ValueError('Cleanup requires matching 2D masks and positive pixel size')
    raw = np.asarray(raw,bool) & np.asarray(roi,bool)
    labels,n = ndi.label(raw,structure=np.ones((3,3),bool))
    rows, anchors = [], []
    keep = np.ones(n+1,bool);keep[0]=False
    for region in regionprops(labels):
        area = float(region.area*px*px)
        record = dict(component=int(region.label), area_um2=area, decision='keep')
        if area < cfg['min_area_um2']:
            record['decision']='remove_small_speck';keep[region.label]=False
        else:
            perimeter=float(region.perimeter_crofton*px)
            raw_circularity=min(1.,float(4*np.pi*area/perimeter**2)) if perimeter else 0.
            eccentricity=float(region.eccentricity)
            record.update(raw_circularity=raw_circularity,eccentricity=eccentricity)
            is_round=False
            # Small hollow/ragged specks need a more permissive roundness test.
            # Larger components retain the original criteria.
            small = area <= cfg['small_round_max_area_um2']
            eccentricity_limit = max(cfg['round_max_eccentricity'], cfg['small_round_max_eccentricity']) if small else cfg['round_max_eccentricity']
            if eccentricity <= eccentricity_limit:
                solidity=float(region.solidity)
                hull_perimeter=float(perimeter_crofton(region.image_convex))
                circularity=min(1.,float(4*np.pi*region.area_convex/hull_perimeter**2)) if hull_perimeter else 0.
                record.update(solidity=solidity,circularity=circularity)
                regular_round = (eccentricity <= cfg['round_max_eccentricity'] and solidity >= cfg['round_min_solidity'])
                small_round = (small and eccentricity <= cfg['small_round_max_eccentricity'] and solidity >= cfg['small_round_min_solidity'])
                is_round = circularity >= cfg['round_min_circularity'] and (regular_round or small_round)
            if is_round:
                record['decision']='remove_disconnected_round_object';keep[region.label]=False
            elif area >= cfg['large_area_um2']:
                anchors.append(region.label);record['decision']='keep_large_object'
        rows.append(record)
    large = np.isin(labels,anchors) if anchors else np.zeros_like(raw)
    warnings=[]
    if anchors:
        distance=ndi.distance_transform_edt(~large,sampling=px)
        distances=ndi.minimum(distance,labels,index=np.arange(1,n+1))
        del distance
        for record,d in zip(rows,distances):
            record['distance_to_large_um']=float(d)
            label=record['component']
            if keep[label] and d>cfg['max_distance_um']:
                keep[label]=False;record['decision']='remove_distant_fragment'
    elif raw.any():
        warnings.append('No non-round large component: distance removal and large-object repair were skipped.')
    retained=keep[labels]
    removed=raw & ~retained
    repaired=large.copy()
    if anchors and cfg['closing_radius_um']>0:
        repaired |= isotropic_closing(large,radius=cfg['closing_radius_um']/px)
    repaired &= roi
    if anchors and cfg['max_hole_area_um2']>0:
        holes=ndi.binary_fill_holes(repaired) & ~repaired & roi
        hole_labels,nh=ndi.label(holes)
        sizes=np.bincount(hole_labels.ravel())*px*px
        fill=sizes<=cfg['max_hole_area_um2'];fill[0]=False
        repaired |= fill[hole_labels]
    # Repairs cannot resurrect components deliberately removed above.
    clean=(retained | repaired) & roi & ~removed
    # A removed ring can strand fill pixels inside it. Repair must attach to a
    # retained object; it must never create an independent object of its own.
    connected=ndi.binary_propagation(retained,structure=np.ones((3,3),bool),mask=clean)
    detached_repair_area=float((clean & ~connected).sum()*px*px)
    clean=connected
    added=clean & ~raw
    record=dict(enabled=True,settings=cfg,connectivity=8,roundness_method='convex_outline_circularity_with_raw_solidity_and_eccentricity',
        raw_component_count=n,large_component_count=len(anchors),
        cleaned_component_count=int(ndi.label(clean,structure=np.ones((3,3),bool))[1]),
        removed_component_count=int(sum(not keep[r['component']] for r in rows)),
        raw_area_um2=float(raw.sum()*px*px),cleaned_area_um2=float(clean.sum()*px*px),
        removed_area_um2=float((raw & ~clean).sum()*px*px),added_area_um2=float(added.sum()*px*px),
        detached_repair_area_um2=detached_repair_area,
        warnings=warnings,components=rows)
    return clean,dict(cleanup_removed=raw & ~clean,cleanup_added=added),record
