import tensorflow as tf
from tensorflow.keras import layers, Model

# Convolutional Encoder for Image Input (X0 -> 256x256x3)
class ConvEncoder(Model):
    def __init__(self):
        super(ConvEncoder, self).__init__()
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu')
        self.pool1 = layers.MaxPooling2D(pool_size=(2, 2))
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu')
        self.pool2 = layers.MaxPooling2D(pool_size=(2, 2))
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)

# Text Embedding Reducer - Accepts 2D tensor
class VanillaEncoder(Model):
    def __init__(self):
        super(VanillaEncoder, self).__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(64, activation='relu')
        self.output_layer = layers.Dense(300, activation='relu')  

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

# FeedForward Network
class FeedForwardNetwork(Model):
    def __init__(self):
        super(FeedForwardNetwork, self).__init__()
        self.conv1 = layers.Conv1D(32, 3, activation='relu')
        self.pool1 = layers.MaxPooling1D(pool_size=2)
        self.conv2 = layers.Conv1D(64, 3, activation='relu')
        self.pool2 = layers.MaxPooling1D(pool_size=2)
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  

    def call(self, inputs):
        if len(inputs.shape) == 2:
            inputs = tf.expand_dims(inputs, axis=-1)
        
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)
    
# Vanilla Decoder for Text Reconstruction
class VanillaDecoder(Model):
    def __init__(self):
        super(VanillaDecoder, self).__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(64, activation='relu')
        self.output_layer = layers.Dense(300, activation='relu')  

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

# Decoder for Image Reconstruction
class ConvDecoder(Model):
    def __init__(self):
        super(ConvDecoder, self).__init__()
        self.dense1 = layers.Dense(150, activation='relu')
        self.dense2 = layers.Dense(100, activation='relu')
        self.output_layer = layers.Dense(256 * 256 * 3, activation='sigmoid')

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.output_layer(x)
        return tf.reshape(x, (-1, 256, 256, 3))

# Phase 1 Model
class Phase1Model(Model):
    def __init__(self):
        super(Phase1Model, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vanilla_encoder = VanillaEncoder()
        self.feed_forward = FeedForwardNetwork()
        self.conv_decoder = ConvDecoder()
        self.vanilla_decoder = VanillaDecoder()  

    def call(self, inputs):
        X0, X1 = inputs
        
        # Encode Image and Text
        X0_features = self.conv_encoder(X0)
        X1_features = self.vanilla_encoder(X1)
        
        # Concatenate and Process through FeedForward Network
        combined = layers.concatenate([X0_features, X1_features])
        joint_representation = self.feed_forward(combined)
        
        # Decode
        X0_prime = self.conv_decoder(joint_representation)  
        X1_prime = self.vanilla_decoder(X1_features) 
        
        return X0_prime, X1_prime

# Phase 2 Model
class Phase2Model(Model):
    def __init__(self):
        super(Phase2Model, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vanilla_encoder = VanillaEncoder()
        self.feed_forward = FeedForwardNetwork()
        self.conv_decoder = ConvDecoder()
        self.vanilla_decoder = VanillaDecoder()  
        
        # Pre-define Dense layers for resizing
        self.X2_resizer = layers.Dense(300, activation='relu')  
        self.X0_resizer = layers.Dense(300, activation='relu') 

    def call(self, inputs):
        X0, X1, X2 = inputs
        
        # Resize X2 to match the required dimension
        X2 = self.X2_resizer(X2)
        
        # Encode Image and Texts
        X0_features = self.conv_encoder(X0)
        X0_features = self.X0_resizer(X0_features)  
        X1_features = self.vanilla_encoder(X1)
        X2_features = self.vanilla_encoder(X2)
        
        # Concatenate and Process through FeedForward Network
        combined = layers.concatenate([X0_features, X1_features])
        joint_representation = self.feed_forward(combined)
        
        # Decode
        X0_prime = self.conv_decoder(joint_representation) 
        X1_prime = self.vanilla_decoder(X1_features) 
        X2_prime = self.vanilla_decoder(X2_features) 

        # Element-wise Multiplication
        X1_double_prime = layers.multiply([joint_representation, X2_features])
        
        return X0_prime, X1_prime, X2_prime, X1_double_prime
