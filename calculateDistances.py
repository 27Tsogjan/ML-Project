"""Calculate and audit vehicle distances. Run with --help for options.

The source workbook is read only. Matrix indices follow its original row order.

Version 2: rankings use float64 scores recomputed from the feature matrix. The
saved float32 matrices are unchanged. Float32 cannot separate cosine values
within about 6e-8 of 1, which created artificial ties broken by row index.
"""
# Overview of what this script does, in order:
#   1. Read the FeatureTable sheet of the workbook and check it is clean.
#   2. Build the feature matrix X (one row per vehicle, 51 numeric columns).
#   3. Compute three vehicle-by-vehicle matrices from X and save them as .npy:
#        Euclidean distance, Manhattan distance and cosine similarity.
#   4. Verify every stored value, then sample pairs for summary statistics.
#   5. Find each vehicle's top-k nearest neighbors under each measure.
#   6. Compare the measures and write the analysis files (CSV and JSON).
#
# Row i of X, and row/column i of every matrix, is the same vehicle: the one on
# Excel row i + 2 of the workbook. rowMapping.csv records this link.
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity as cosineSimilarity
from threadpoolctl import threadpool_limits as threadpoolLimits

# One-hot category blocks, as column names in the workbook. Each vehicle has
# exactly one 1 in each block. engine_type is added in main(), because its
# columns are read from the workbook (every column after transmission 'M').
GROUPS = {
    'wheel_system': ['RWD', 'FWD', 'AWD', '4WD', '4X2'],
    'fuel_type': ['Gasoline', 'Diesel', 'Flex Fuel Vehicle', 'Hybrid', 'Biodiesel', 'Compressed Natural Gas', 'Propane'],
    'transmission': ['A', 'CVT', 'Dual Clutch', 'M'],
}
# Numeric columns that arrive already z-scored in the workbook. They are used as is.
SCALED = ['mileage_scaled', 'engine_displacement_scaled', 'horsepower_scaled', 'city_fuel_economy_scaled', 'highway_fuel_economy_scaled']
# The three measures and their output files, in matching order.
METRICS = ['euclidean', 'manhattan', 'cosine']
FILENAMES = ['euclideanDistances.npy', 'manhattanDistances.npy', 'cosineSimilarities.npy']


def stats(x):
    # Summary of a set of values: min, 1st/25th/50th/75th/99th percentiles,
    # max, mean and standard deviation.
    return dict(zip(['min', 'p01', 'p25', 'median', 'p75', 'p99', 'max'], map(float, np.quantile(x, [0, .01, .25, .5, .75, .99, 1])))) | {'mean': float(np.mean(x)), 'std': float(np.std(x))}


def rankingKey(X, rows, name):
    # Scores used to rank neighbors: for each vehicle in `rows`, a score against
    # every vehicle, where smaller always means more similar.
    # Float64 keys, ascending. For cosine, |u - v|^2 / 2 equals 1 - cosine for
    # unit vectors and keeps full precision near cosine = 1.
    if name == 'cosine':
        # Scale every vehicle's vector to length 1 first.
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        return 0.5 * cdist(U[rows], U, 'sqeuclidean')
    # 'cityblock' is SciPy's name for Manhattan distance.
    return cdist(X[rows], X, 'euclidean' if name == 'euclidean' else 'cityblock')


def topK(values, selfIndex, k, similarity=False):
    # Return the row indices of the k best scores in `values`, best first.
    # similarity=True means larger is better, so scores are negated first.
    # Ties in the float64 key break by original row index.
    score = -np.asarray(values, dtype=np.float64) if similarity else np.asarray(values, dtype=np.float64).copy()
    # A vehicle is never its own neighbor.
    score[selfIndex] = np.inf
    # Find the k-th best score without a full sort, keep everything at least
    # that good (this can be more than k when there are ties), then sort those
    # by score and, for equal scores, by row index.
    threshold = np.partition(score, k - 1)[k - 1]
    eligible = np.flatnonzero(score <= threshold)
    return eligible[np.lexsort((eligible, score[eligible]))[:k]]


def main():
    # Command-line options. Only --input is required.
    #   --input       FeatureMatrix.csv or an Excel workbook with FeatureTable
    #   --output      folder for all results; existing files there are overwritten
    #   --block-size  rows computed at a time, which limits memory use
    #   --k           number of nearest neighbors to keep per vehicle
    #   --seed        random seed for the spot checks and sampled pairs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # Step 1: Read and validate the feature table.

    if args.input.suffix.lower() == '.csv':
        df = pd.read_csv(args.input)
    else:
        df = pd.read_excel(args.input, sheet_name='FeatureTable')
    if len(df) < 2 or not 1 <= args.k < len(df) or args.block_size < 1:
        raise ValueError('Require at least 2 vehicles, 1 <= k < n, and a positive block size.')
    # listing_id identifies the vehicle. It is a label, not a feature.
    assert df.listing_id.notna().all() and df.listing_id.is_unique, 'Invalid listing IDs'
    features = df.drop(columns='listing_id').astype(np.float64)
    assert np.isfinite(features.to_numpy()).all(), 'Missing/infinite features'
    assert all(c in features for c in SCALED + ['year', 'maximum_seating'])
    # This workbook has four complete one-hot blocks. Do not infer new categories.
    GROUPS['engine_type'] = list(df.columns[df.columns.get_loc('M') + 1:])
    # Each block must hold only 0s and 1s, with exactly one 1 per vehicle.
    for name, cols in GROUPS.items():
        assert np.isin(df[cols], [0, 1]).all(), f'Nonbinary {name}'
        assert (df[cols].sum(axis=1) == 1).all(), f'Invalid one-hot block {name}'
    # Stop if the workbook has any column not accounted for above.
    assert set(features.columns) == set(SCALED + ['year', 'maximum_seating'] + sum(GROUPS.values(), [])), 'Unexpected features'

    # Step 2: Build the feature matrix.

    # Keep an unscaled copy for the before/after scaling comparison later on.
    raw = features.to_numpy(copy=True)
    changes = {}
    # Preserve the five existing z-score columns (sample SD = 1 in this file).
    # Year and seating arrive in raw units (e.g. 2017, 5 seats). Convert them to
    # z-scores so they are on the same scale as the other numeric columns.
    for col in ['year', 'maximum_seating']:
        mean, sd = float(features[col].mean()), float(features[col].std(ddof=1))
        assert sd > 0
        features[col] = (features[col] - mean) / sd
        changes[col] = {'mean': mean, 'sample_sd': sd, 'formula': '(value - mean) / sample_sd'}
    X = features.to_numpy(dtype=np.float64)
    # Cosine similarity is undefined for an all-zero vector.
    assert (np.linalg.norm(X, axis=1) > 0).all(), 'Cosine requires nonzero vectors'
    n, p = X.shape
    # Save X and the files that link each matrix row to a vehicle.
    np.save(out / 'featureMatrix.npy', X)
    np.save(out / 'listingIds.npy', df.listing_id.to_numpy())
    features.to_csv(out / 'preparedFeatures.csv', index=False)
    # rowMapping.csv: matrix row -> Excel row -> listing ID, plus readable
    # category labels (the name of the column holding the 1 in each block).
    mapping = pd.DataFrame({'matrix_index': np.arange(n), 'excel_row': np.arange(n) + 2, 'listing_id': df.listing_id, 'year': df.year, 'maximum_seating': df.maximum_seating})
    for name, cols in GROUPS.items():
        mapping[name] = df[cols].idxmax(axis=1)
    mapping.to_csv(out / 'rowMapping.csv', index=False)
    (out / 'feature_names.json').write_text(json.dumps(list(features.columns), indent=2))
    # Record where the data came from (with the workbook's SHA-256 hash) and
    # exactly how it was prepared.
    (out / 'preprocessing.json').write_text(json.dumps({'source': args.input.name, 'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'excluded': ['listing_id'], 'standardized_here': changes, 'existing_scaled_columns_preserved': SCALED, 'one_hot_groups_preserved': GROUPS, 'body_type': 'absent from supplied workbook', 'dtype': 'float32 matrices, float64 features and computation', 'weighting': 'Equal feature weights. One-hot blocks remain 0/1. Engine type also encodes some fuel information.', 'index_order': 'original Excel row order; zero-based matrix_index + 2 = Excel row'}, indent=2))

    # Step 3: Compute the three n-by-n matrices.

    # open_memmap creates each .npy file on disk and writes into it directly,
    # so the full 10,000 x 10,000 matrices (about 400 MB each) never have to fit in RAM.
    matrices = [np.lib.format.open_memmap(out / name, mode='w+', dtype=np.float32, shape=(n,n)) for name in FILENAMES]
    # Calculate upper block triangle and mirror it for exact stored symmetry.
    # The work is split into square blocks of rows (aa) and columns (bb). Only
    # blocks on or above the diagonal are computed; each is also copied,
    # transposed, below the diagonal, because distance(i, j) = distance(j, i).
    with threadpoolLimits(limits=2):
        for a in range(0, n, args.block_size):
            aa = slice(a, min(n, a + args.block_size))
            for b in range(a, n, args.block_size):
                bb = slice(b, min(n, b + args.block_size))
                # Computed in float64. Cosine is clipped to [-1, 1] to remove rounding overshoot.
                blocks = [cdist(X[aa], X[bb], 'euclidean'), cdist(X[aa], X[bb], 'cityblock'), np.clip(cosineSimilarity(X[aa], X[bb]), -1, 1)]
                for matrix, block in zip(matrices, blocks):
                    # Stored as float32 to halve the file size.
                    block = block.astype(np.float32)
                    # A diagonal block: copy its upper triangle onto its lower
                    # triangle so the stored values are exactly symmetric.
                    if a == b:
                        block = np.triu(block) + np.triu(block, 1).T
                    matrix[aa,bb] = block
                    if a != b:
                        matrix[bb,aa] = block.T
            print(f'Calculated rows through {aa.stop}/{n}', flush=True)
    # A vehicle compared with itself: distance 0, cosine similarity 1.
    for m, diagonal in zip(matrices, [0,0,1]):
        np.fill_diagonal(m, diagonal)
        m.flush()

    # Step 4: Verify the stored matrices.

    # Verify every element's range, finiteness and symmetry in bounded memory.
    checks = {}
    rng = np.random.default_rng(args.seed)
    # 1,000 random (i, j) pairs, recomputed with plain formulas independent of
    # cdist and cosine_similarity, to check the stored values.
    vi, vj = rng.integers(0, n, (2, 1000))
    expected = [np.linalg.norm(X[vi]-X[vj],axis=1), np.abs(X[vi]-X[vj]).sum(axis=1), np.einsum('ij,ij->i',X[vi],X[vj])/(np.linalg.norm(X[vi],axis=1)*np.linalg.norm(X[vj],axis=1))]
    for name, m, exp in zip(METRICS, matrices, expected):
        lo, hi = np.inf, -np.inf
        # Check each block of rows equals the matching block of columns
        # (symmetry), has no NaN or infinity, and track the overall min and max.
        for a in range(0,n,args.block_size):
            block = m[a:a+args.block_size]
            assert np.isfinite(block).all()
            assert np.array_equal(block, m[:,a:a+args.block_size].T)
            lo, hi = min(lo,float(block.min())), max(hi,float(block.max()))
        # Distances are never negative; cosine lies between -1 and 1.
        assert lo >= (-1 if name == 'cosine' else 0)
        assert name != 'cosine' or hi <= 1
        assert np.allclose(m[vi,vj],exp,rtol=2e-6,atol=2e-6)
        checks[name] = {'shape': list(m.shape), 'dtype': str(m.dtype), 'all_finite': True, 'exact_symmetry': True, 'diagonal': float(m[0,0]), 'min_all_entries': lo, 'max_all_entries': hi, 'independent_formula_checks':1000, 'max_formula_absolute_error': float(np.max(np.abs(m[vi,vj]-exp)))}

    # Same reproducible 100,000 distinct unordered nonself pairs for all metrics.
    # Every pair i < j is numbered 0 .. total_pairs - 1, row by row. A random
    # sample of those numbers is converted back into (i, j): offsets[i] is the
    # number of the first pair in row i.
    totalPairs = n*(n-1)//2
    sampleSize = min(100000,totalPairs)
    q = rng.choice(totalPairs, sampleSize, replace=False)
    offsets = np.arange(n,dtype=np.int64)*(2*n-np.arange(n,dtype=np.int64)-1)//2
    ii = np.searchsorted(offsets,q,side='right')-1
    jj = ii + 1 + q-offsets[ii]
    assert (ii < jj).all()
    pairSamples = {name: np.asarray(m[ii,jj]) for name,m in zip(METRICS,matrices)}
    # Cosine for the same pairs before year and seating were standardized,
    # to show how much that scaling changes cosine.
    rawcos = np.einsum('ij,ij->i',raw[ii],raw[jj])/(np.linalg.norm(raw[ii],axis=1)*np.linalg.norm(raw[jj],axis=1))
    pd.DataFrame({'i':ii,'j':jj,**pairSamples,'cosine_before_scaling_year_seating':rawcos}).to_csv(out/'sampledPairs.csv', index=False)

    # Step 5: Find the top-k nearest neighbors for every vehicle.

    # Rankings use float64 keys recomputed from X, not the float32 matrices (see
    # the docstring at the top).
    neighbors = {}
    records = []
    boundaryTies = {}
    for name in METRICS:
        neighbors[name] = np.empty((n,args.k), dtype=np.int32)
        boundaryTies[name] = 0
        for a in range(0, n, args.block_size):
            with threadpoolLimits(limits=2):
                key = rankingKey(X, slice(a, min(n, a + args.block_size)), name)
            for t, i in enumerate(range(a, min(n, a + args.block_size))):
                # Take k + 1 neighbors so a tie at the cutoff can be detected.
                ranked = topK(key[t], i, args.k + 1)
                neighbors[name][i] = ranked[:args.k]
                # A tie between ranks k and k+1 means the top-k set depends on the tie rule.
                boundaryTies[name] += int(key[t][ranked[-2]] == key[t][ranked[-1]])
                for rank,j in enumerate(neighbors[name][i],1):
                    # Report cosine as a similarity again (1 - key) in the output.
                    score = 1 - key[t][j] if name == 'cosine' else key[t][j]
                    records.append((name,i,int(df.listing_id.iloc[i]),rank,int(j),int(df.listing_id.iloc[j]),float(score)))
        print(f'Ranked {name}', flush=True)
    pd.DataFrame(records,columns=['metric','query_index','query_listing_id','rank','neighbor_index','neighbor_listing_id','score']).to_csv(out/'nearestNeighborsTop10.csv',index=False)
    np.savez(out/'neighbor_indices_top10.npz',**neighbors)

    # Step 6: Compare the distance measures.

    # Overlap@k: for each vehicle, the share of its top-k neighbors that two
    # measures have in common (1.0 = the same k neighbors).
    overlap = {}
    for a,b in [('euclidean','manhattan'),('euclidean','cosine'),('manhattan','cosine')]:
        values = np.array([len(set(x)&set(y))/args.k for x,y in zip(neighbors[a],neighbors[b])])
        overlap[a+'_'+b] = stats(values)
    # Category check: how often a neighbor shares the query's category (e.g. the
    # same fuel type), compared with the rate for two vehicles picked at random.
    # Categories are inputs to X, so this is a sanity check, not a validation.
    agreement=[]
    for name,idx in neighbors.items():
        for group in GROUPS:
            labels = mapping[group].to_numpy()
            observed = float(np.mean(labels[:,None] == labels[idx]))
            counts = pd.Series(labels).value_counts().to_numpy()
            randomMatch = float(np.sum(counts*(counts-1))/(n*(n-1)))
            agreement.append({'metric':name,'feature_group':group,'top10_match_rate':observed,'random_other_vehicle_match_rate':randomMatch})
    pd.DataFrame(agreement).to_csv(out/'categoricalNeighborAgreement.csv',index=False)
    # Representation sensitivity on 200 reproducible queries, without saving raw matrices.
    # For 200 random vehicles, find neighbors using the unscaled features and
    # measure what share of the scaled-feature neighbors stay the same.
    queryIndices = rng.choice(n,min(200,n),replace=False)
    pd.DataFrame({'matrix_index':queryIndices,'listing_id':df.listing_id.to_numpy()[queryIndices]}).to_csv(out/'preprocessingComparisonQueries.csv',index=False)
    beforeAfter=[]
    with threadpoolLimits(limits=2):
        rawMatrices=[rankingKey(raw,queryIndices,name) for name in METRICS]
    for name,m in zip(METRICS,rawMatrices):
        vals=[len(set(topK(m[t],int(i),args.k))&set(neighbors[name][i]))/args.k for t,i in enumerate(queryIndices)]
        beforeAfter.append({'metric':name,'queries':len(queryIndices),'mean_top10_overlap_before_after_scaling':float(np.mean(vals))})
    pd.DataFrame(beforeAfter).to_csv(out/'preprocessingSensitivity.csv',index=False)
    # A typical query, chosen by median distance to the full-sample feature mean.
    # Its neighbor lists under all three measures are saved as a worked example.
    typical=int(np.argsort(np.linalg.norm(X-X.mean(axis=0),axis=1),kind='stable')[n//2])
    examples=[]
    for name in METRICS:
        key = rankingKey(X, [typical], name)[0]
        for rank,j in enumerate(neighbors[name][typical],1):
            examples.append({'metric':name,'rank':rank,'score':float(1 - key[j] if name == 'cosine' else key[j]),**mapping.iloc[j].to_dict()})
    pd.DataFrame(examples).to_csv(out/'exampleQueryNeighbors.csv',index=False)
    # Repeated vectors: different listings whose 51 features are all identical.
    # Their neighbor lists contain exact ties, so overlap is also reported
    # separately for queries with and without a repeated vector.
    unique,counts=np.unique(X,axis=0,return_counts=True)
    duplicateGroups=counts[counts>1]
    noDuplicateQueries = ~features.duplicated(keep=False).to_numpy()
    overlapWithoutDuplicateQueries = {a+'_'+b: float(np.mean([len(set(x)&set(y))/args.k for x,y in zip(neighbors[a][noDuplicateQueries],neighbors[b][noDuplicateQueries])])) for a,b in [('euclidean','manhattan'),('euclidean','cosine'),('manhattan','cosine')]} if noDuplicateQueries.any() else {}
    # summary.json collects dataset facts, sampled score distributions, overlap,
    # category agreement, scaling sensitivity, rank correlations between the
    # measures, and the software versions used.
    summary = {'vehicles':n,'features':p,'unordered_nonself_pairs':totalPairs,'sample_pairs':sampleSize,'seed':args.seed,'top_k':args.k,'year_range':[int(df.year.min()),int(df.year.max())],'missing_feature_cells':int(df.isna().sum().sum()),'duplicate_listing_ids':int(df.listing_id.duplicated().sum()),'unique_feature_vectors':len(unique),'duplicate_feature_rows_beyond_first':int(n-len(unique)),'vehicles_in_duplicate_groups':int(duplicateGroups.sum()),'identical_vector_nonself_pairs':int(np.sum(duplicateGroups*(duplicateGroups-1)//2)),'pair_summary':{name:stats(v) for name,v in pairSamples.items()},'cosine_before_scaling':stats(rawcos),'top10_overlap':overlap,'categorical_agreement':agreement,'preprocessing_sensitivity':beforeAfter,'example_query':mapping.iloc[typical].to_dict(),'sampled_spearman':{'euclidean_manhattan':float(spearmanr(pairSamples['euclidean'],pairSamples['manhattan']).statistic),'euclidean_cosine_distance':float(spearmanr(pairSamples['euclidean'],1-pairSamples['cosine']).statistic)},'feature_source':args.input.name,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},'runtime_seconds':time.time()-start}
    summary['queries_without_exact_feature_duplicates'] = int(noDuplicateQueries.sum())
    summary['top10_overlap_without_duplicate_queries'] = overlapWithoutDuplicateQueries
    summary['top10_overlap_repeated_vector_queries'] = {a+'_'+b: float(np.mean([len(set(x)&set(y))/args.k for x,y in zip(neighbors[a][~noDuplicateQueries],neighbors[b][~noDuplicateQueries])])) for a,b in [('euclidean','manhattan'),('euclidean','cosine'),('manhattan','cosine')]}
    summary['sampled_spearman']['manhattan_cosine_distance'] = float(spearmanr(pairSamples['manhattan'],1-pairSamples['cosine']).statistic)
    summary['ranking_precision'] = 'float64 keys recomputed from X; cosine ranked by |u-v|^2/2 on unit vectors; ties by row index'
    summary['queries_with_tie_between_rank_k_and_k_plus_1'] = boundaryTies
    # How many off-diagonal cosine values were rounded to exactly 1.0 in the
    # float32 file (the precision problem fixed in version 2).
    summary['nonself_float32_cosine_entries_equal_1'] = int(sum(int((np.asarray(matrices[2][a:a+args.block_size]) == 1).sum()) for a in range(0, n, args.block_size)) - n)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'validation.json').write_text(json.dumps(checks,indent=2))
    # Full input is retained alongside features for the original units that exist.
    df.to_csv(out/'sourceFeatureTable.csv',index=False)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
