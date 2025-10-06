import keras
from keras.src.layers import Flatten, Dropout,BatchNormalization
from keras import layers
from keras import ops


def create_model(timesteps,n_features,unit,mult_factor=1):
    model = keras.Sequential()
    model.add(layers.LSTM(unit, activation='relu', input_shape=(timesteps,n_features), return_sequences=True))
    model.add(layers.LSTM(unit*mult_factor, activation='relu', return_sequences=False))
    model.add(BatchNormalization())
    model.add(layers.RepeatVector(3))
    model.add(layers.LSTM(unit, activation='relu', return_sequences=True))
    model.add(layers.LSTM(unit*mult_factor, activation='relu', return_sequences=False))
    model.add(layers.Dense(1))
    return model

    
