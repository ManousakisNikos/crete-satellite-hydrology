import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_ml_features import NUMERIC, CATEGORICAL, CONTEXT
from run_ml_baselines import KEYS, FOLDS, validate, weights, summarize, fit_predict
from run_ml_nonlinear import tree_pipeline

GRID = {
    'ridge': [{'alpha': a} for a in [0.1, 1., 10., 100.]],
    'rf': [dict(n_estimators=200, max_depth=d, min_samples_leaf=l) for d,l in [(5,10),(3,15),(8,5)]],
    'gb': [dict(n_estimators=n, learning_rate=r, max_depth=d, min_samples_leaf=10) for n,r,d in [(100,.05,2),(100,.05,1),(150,.03,2),(150,.05,3)]]
}


def configurations():
    yield 'station_mean', 0, {}
    for family, options in GRID.items():
        for variant in ['seasonal', 'satellite']:
            for i, params in enumerate(options):
                yield f'{variant}_{family}', i, params.copy()


def make_pipeline(sensor, model, params):
    variant, family = model.split('_')
    if variant not in ['seasonal', 'satellite'] or family not in GRID:
        raise ValueError('Unknown model')
    if family != 'ridge':
        pipe, columns = tree_pipeline(sensor, model)
        pipe.set_params(**{f'model__{k}': v for k,v in params.items()})
        return pipe, columns, 'model'
    numeric = CONTEXT + (NUMERIC[sensor] if variant == 'satellite' else [])
    categorical = ['station_id'] + (CATEGORICAL[sensor] if variant == 'satellite' else [])
    pipe = Pipeline([('features', ColumnTransformer([
        ('numeric', StandardScaler(), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)
    ])), ('ridge', Ridge(**params))])
    return pipe, numeric + categorical, 'ridge'


def predict(train, valid, sensor, model, params):
    if train.empty or valid.empty or train.acquisition_date.max() >= valid.acquisition_date.min():
        raise ValueError('Invalid chronological split')
    if not set(valid.station_id).issubset(train.station_id):
        raise ValueError('Validation station absent from training')
    if model == 'station_mean':
        return fit_predict(train, valid, sensor, model)
    reference = train.drop_duplicates(KEYS).groupby('station_id').water_level.mean()
    pipe, columns, step = make_pipeline(sensor, model, params)
    pipe.fit(train[columns], train.water_level.to_numpy() - train.station_id.map(reference).to_numpy(), **{f'{step}__sample_weight': weights(train).to_numpy()})
    return valid.station_id.map(reference).to_numpy() + pipe.predict(valid[columns])


def evaluate(frame, sensor, configs=None):
    frame = validate(frame, sensor)
    predictions = []
    for model, config, params in configurations() if configs is None else configs:
        for start,end in FOLDS:
            train = frame.loc[frame.acquisition_date < pd.Timestamp(start)]
            valid = frame.loc[frame.acquisition_date.between(pd.Timestamp(start), pd.Timestamp(end))]
            rows = valid[KEYS + ['station_name','water_level']].copy()
            rows['prediction'] = predict(train, valid, sensor, model, params)
            daily = rows.groupby(KEYS + ['station_name'], as_index=False).agg(water_level=('water_level','first'), prediction=('prediction','mean'), acquisitions=('prediction','size'))
            daily['sensor'] = sensor
            daily['model'] = model
            daily['config'] = config
            daily['parameters'] = json.dumps(params, sort_keys=True)
            daily['fold'] = start
            predictions.append(daily)
    return pd.concat(predictions, ignore_index=True)


def select(summary):
    ranked = summary.sort_values(['macro_station_mae','model','config'], kind='stable')
    families = ranked.groupby(['sensor','model'], sort=False).head(1).copy()
    winners = []
    for sensor,group in families.groupby('sensor', sort=True):
        seasonal = group.loc[group.model.str.startswith('seasonal_') | group.model.eq('station_mean')].iloc[0]
        satellite = group.loc[group.model.str.startswith('satellite_')].iloc[0]
        matched = group.loc[group.model.eq(satellite.model.replace('satellite_','seasonal_',1))].iloc[0]
        same = summary.loc[summary.sensor.eq(sensor) & summary.model.eq(matched.model) & summary.config.eq(satellite.config)].iloc[0]
        for role,row in [('best_context',seasonal),('best_satellite',satellite),('matched_family_context',matched),('matched_parameters_context',same)]:
            winners.append({'sensor':sensor,'role':role,'model':row.model,'config':int(row.config),'parameters':row.parameters,'macro_station_mae':float(row.macro_station_mae)})
    return families,pd.DataFrame(winners)


def main(root):
    source = root / 'data/processed/ml_features/water_level_v1'
    out = root / 'outputs/reports/ml_tuning/validation_2018'
    parts = []
    for sensor in NUMERIC:
        print('Tuning:',sensor,flush=True)
        parts.append(evaluate(pd.read_csv(source / f'train_2018_{sensor}.csv'),sensor))
    predictions = pd.concat(parts,ignore_index=True)
    keys = ['sensor','model','config','parameters']
    summary = summarize(predictions,keys)
    best,winners = select(summary)
    out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(out/'grid_results.csv',index=False)
    best.to_csv(out/'best_by_family.csv',index=False)
    winners.to_csv(out/'selected_candidates.csv',index=False)
    summarize(predictions,keys+['fold']).to_csv(out/'grid_by_fold.csv',index=False)
    predictions.to_csv(out/'validation_predictions.csv',index=False)
    manifest = {'selection_metric':'macro_station_mae','folds':FOLDS,'grid':GRID,'selection':json.loads(winners.to_json(orient='records')),'scope':'2018 development only; same folds used for selection, not independent performance estimates; 2026 not read'}
    (out/'selection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(winners[['sensor','role','model','config','macro_station_mae']].round(4).to_string(index=False))
    print('Saved:',out)
    print('2018 only. Selection on development folds. No 2026 test file read.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
