import numpy as np
import matplotlib.pyplot as plt
import pyarrow.feather as feather
from sklearn.datasets import make_blobs
from models.GMM.gmm import GMM  # Assuming the GMM class is in a file named gmm.py

# Generate sample data
n_samples = 300
n_components = 3
X, y_true = make_blobs(n_samples=n_samples, centers=n_components, cluster_std=0.5, random_state=0)

# Initialize and fit the GMM
gmm = GMM(n_components=n_components)

try:
    print("Fitting GMM...")
    gmm.fit(X)
    print("Fitting complete.")

    # Get cluster assignments
    y_pred = gmm.predict(X)

    # Plot the results
    plt.figure(figsize=(10, 8))
    plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', alpha=0.8)
    plt.scatter(gmm.means[:, 0], gmm.means[:, 1], c='red', s=200, alpha=0.8, marker='x')
    plt.title('GMM Clustering on Sample Dataset')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()

    # Print model parameters
    params = gmm.getParams()
    print("\nWeights:", params['weights'])
    print("Means:\n", params['means'])
    print("Covariances:")
    for i, cov in enumerate(params['covariances']):
        print(f"Cluster {i}:\n", cov)

    # Calculate and print log-likelihood
    log_likelihood = gmm.getLikelihood(X)
    print(f"\nLog-likelihood: {log_likelihood}")

    # Print membership probabilities for first 5 data points
    memberships = gmm.getMembership(X[:5])
    print("\nMembership probabilities for first 5 data points:")
    print(memberships)

except Exception as e:
    print(f"An error occurred: {str(e)}")
    
    # Print the state of the GMM object
    print("\nGMM state at the time of error:")
    print("Weights:", gmm.weights)
    print("Means:", gmm.means)
    print("Covariances:", gmm.covariances)

    # If the error occurred during the fit method, try to identify where
    if hasattr(gmm, 'iteration'):
        print(f"Error occurred during iteration {gmm.iteration}")

    # Try to get likelihood even if fit failed
    try:
        log_likelihood = gmm.getLikelihood(X)
        print(f"\nLog-likelihood: {log_likelihood}")
    except Exception as e2:
        print(f"Couldn't calculate log-likelihood: {str(e2)}")

