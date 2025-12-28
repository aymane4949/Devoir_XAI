import gower
import numpy as np

from sklearn import ensemble
from Dataset.dataset import Dataset

def generate_whatif(x_interest, model, dataset) : 
  
  """
  Computes whatif counterfactuals for binary classification models, 
  i.e., the closest data point with a different prediction.
  Parameter: 
    x_interest (np.array with shape (1, num_features)): Datapoint of interest.
    model: Binary classifier which has a predict method.
    dataset (np.array with shape (?, num_features)): Input data
    from which a counterfactual is selected from.

  Returns:
    counterfactual (np.array with shape (1, num_features)): the closest 
    observation/row to x_interest of the input dataset with a different prediction 
    than x_interest. 
  """
  
  # (i) Get prediction for x_interest
  pred_interest = model.predict(x_interest)[0]
  
  # Get predictions for all points in dataset
  pred_dataset = model.predict(dataset)
  
  # (i) Extract subset with different predictions
  different_pred_mask = pred_dataset != pred_interest
  different_pred_points = dataset[different_pred_mask]
  
  # Check if there are any points with different prediction
  if len(different_pred_points) == 0:
    return None
  
  # (ii) Calculate Gower distances between x_interest and remaining points
  # Combine x_interest and different_pred_points for gower distance calculation
  combined = np.vstack([x_interest, different_pred_points])
  
  # Calculate Gower distance matrix
  distances = gower.gower_matrix(combined)
  
  # Extract distances from x_interest (first row) to all other points
  distances_to_interest = distances[0, 1:]
  
  # (iii) Find the closest point (minimum distance)
  closest_idx = np.argmin(distances_to_interest)
  
  # Return the closest counterfactual
  counterfactual = different_pred_points[closest_idx].reshape(1, -1)
  
  return counterfactual


def evaluate_counterfactual(counterfactual, x_interest, model) :
  """
   Evaluates if counterfactuals are minimal, i.e., if setting one feature to 
   the value of x_interest still results in a different prediction than for x_interest.
   
   Parameter: 
   counterfactual (np.array with shape (1, num_features)): Counterfactual of `x_interest`. 
   x_interest (np.array with shape (1, num_features)): Datapoint of interest. 
   model: Binary classifier which has a predict method.
  
   Returns: 
   List with indices of features that if set for the counterfactual to the value of 
   `x_interest`, still leads to a different prediction than for x_interest. 
  """
  
  # Get prediction for x_interest
  pred_interest = model.predict(x_interest)[0]
  
  # List to store non-essential feature indices
  non_essential_features = []
  
  # Get number of features
  num_features = counterfactual.shape[1]
  
  # Loop over each feature
  for feature_idx in range(num_features):
    # Create a copy of the counterfactual
    modified_cf = counterfactual.copy()
    
    # Replace this feature with the value from x_interest
    modified_cf[0, feature_idx] = x_interest[0, feature_idx]
    
    # Get prediction for modified counterfactual
    pred_modified = model.predict(modified_cf)[0]
    
    # If prediction is still different from x_interest, this feature is not essential
    if pred_modified != pred_interest:
      non_essential_features.append(feature_idx)
  
  return non_essential_features


if __name__ == "__main__":
  
  dataset = Dataset("wheat_seeds", range(0, 7), [7], normalize=True, categorical=True)
  print(dataset.get_input_labels())
  print(dataset.get_output_label())
  print(np.unique(dataset.y, return_counts=True))
    
  # Create a binary classification task
  y = dataset.y
  y[y == 0] = 1
  print(np.unique(dataset.y, return_counts=True))
  
  # Reserve first row of dataset for x_interest, remove from dataset
  X = dataset.X
  x_interest = X[0,:].reshape(1, -1)
  X = np.delete(X, (0), axis = 0)
  y = np.delete(y, (0), axis = 0)
  
  # Fit a random forest to the data
  model = ensemble.RandomForestClassifier(random_state=0)
  model.fit(X, y)
  
  # Probe on x_interest
  print(x_interest)
  print(model.predict(x_interest))
  
  # Compute counterfactual for x_interest
  cf = generate_whatif(x_interest = x_interest, model = model, dataset = X)
  print(cf)
  print(evaluate_counterfactual(counterfactual = cf, x_interest = x_interest, model = model))
  

