import numpy as np

def Create_Folds_TCN(X_Set,number_of_folds):
    
    rng = np.random.default_rng(7)

        
    #get how many elements are in a single fold
    fold_size = len(X_Set) // number_of_folds

    #indices contains numbers from 0 to the length of X_Set inclusive
    indices = np.arange(len(X_Set))
    
    folds = []

    #K-cross validation requires to suffle the dataset before dividing it into folds.
    rng.shuffle(indices)
    for i in range(number_of_folds):
        #variable i represent a block. For example, with i=0 the test block will be the first one and it starts with the element 0 of the array and end
        #with the element fold_size. To get the start of other blocks multiply i with the block length. 
        
        #test_indices is one block
        test_indices = indices[i * fold_size: (i + 1) * fold_size]
        #train_indices can be one single long block (made from the blocks not used in test_indices) if the block test_indices
        #is at the start or the end of the array, or it can be two separate blocks
        train_indices_1 = indices[:i*fold_size]
        train_indices_2 = indices[(i+1) * fold_size:]
        train_indices = np.concatenate((train_indices_1,train_indices_2))
        #print(train_indices)
        #train_indices = np.concatenate([indices[:i * fold_size], indices[(i + 1) * fold_size:]])
        folds.append((train_indices, test_indices))
    

    return folds
    



def create_sliding_windows(dataX,datay, forecast_horizon):
    X,y = [],[]
    for i in range(len(dataX) - forecast_horizon):
        X.append(dataX[i:(i + forecast_horizon)])
        y.append(datay[i + forecast_horizon])
    return np.array(X),np.array(y)
