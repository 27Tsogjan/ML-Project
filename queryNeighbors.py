"""Read one listing's neighbors without loading a full distance matrix into RAM."""
# Example:
#   python queryNeighbors.py --results results --listing-id 280917931 --metric cosine --k 10
#
# Prints the k most similar vehicles to one listing under one measure, with
# each neighbor's score and category labels. Needs these files in --results:
# rowMapping.csv and featureMatrix.npy (written by calculateDistances.py),
# plus the chosen .npy matrix (in --results, or in --matrices if given).
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Matrix file for each measure.
FILES = {'euclidean':'euclideanDistances.npy', 'manhattan':'manhattanDistances.npy', 'cosine':'cosineSimilarities.npy'}

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--results',
        type=Path,
        default=Path(__file__).resolve().parent / 'results'
    )
    parser.add_argument('--matrices',type=Path,help='Optional separate directory containing the three .npy files')
    parser.add_argument('--listing-id',type=int,required=True)
    parser.add_argument('--metric',choices=list(FILES),default='cosine')
    parser.add_argument('--k',type=int,default=10)
    args=parser.parse_args()
    # Find which matrix row belongs to the requested listing ID.
    mapping=pd.read_csv(args.results/'rowMapping.csv')
    found=mapping.index[mapping.listing_id==args.listing_id].tolist()
    if len(found)!=1:
        raise SystemExit('Listing ID not found uniquely in rowMapping.csv')
    if not 1<=args.k<len(mapping):
        raise SystemExit('k must be between 1 and n-1')
    # mmap_mode='r' opens the 400 MB file without loading it; only the row read
    # below is pulled from disk.
    matrix=np.load((args.matrices or args.results)/FILES[args.metric],mmap_mode='r',allow_pickle=False)
    if matrix.shape!=(len(mapping),len(mapping)):
        raise SystemExit('Matrix and row mapping have different sizes')
    i=found[0]
    # This vehicle's stored scores against every vehicle. Used for display only.
    scores=np.array(matrix[i],dtype=np.float64)
    # Rank with float64 keys from the feature matrix; float32 cosine values near 1 tie artificially.
    # Smaller key = more similar, for all three measures.
    X=np.load(args.results/'featureMatrix.npy',allow_pickle=False)
    if args.metric=='cosine':
        # On length-1 vectors, half the squared distance equals 1 - cosine.
        U=X/np.linalg.norm(X,axis=1,keepdims=True)
        ordering=0.5*((U-U[i])**2).sum(axis=1)
    else:
        # Euclidean: square root of summed squared differences.
        # Manhattan: sum of absolute differences.
        diff=X-X[i]
        ordering=np.sqrt((diff*diff).sum(axis=1)) if args.metric=='euclidean' else np.abs(diff).sum(axis=1)
    # Exclude the vehicle itself.
    ordering[i]=np.inf
    # Sort by key; equal keys are ordered by row index (same rule as calculateDistances.py).
    indices=np.lexsort((np.arange(len(mapping)),ordering))[:args.k]
    # Output: rank, stored score, then the neighbor's rowMapping.csv columns.
    result=mapping.iloc[indices].copy()
    result.insert(0,'rank',np.arange(1,args.k+1))
    result.insert(1,'score',scores[indices])
    print(result.to_string(index=False))
