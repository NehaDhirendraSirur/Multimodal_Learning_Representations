import tensorflow as tf
from tensorflow.keras import layers, Model

# Sampling Layer for VAE
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# ConvEncoder for Image Input
class ConvEncoder(Model):
    def __init__(self):
        super(ConvEncoder, self).__init__()
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu')
        self.pool1 = layers.MaxPooling2D(pool_size=(2, 2))
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu')
        self.pool2 = layers.MaxPooling2D(pool_size=(2, 2))
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  # Latent Dimension

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)

# Vanilla Encoder for Text Embeddings
class VanillaEncoder(Model):
    def __init__(self):
        super(VanillaEncoder, self).__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(64, activation='relu')
        self.output_layer = layers.Dense(300, activation='relu')  # Latent Dimension

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

# VAE Encoder for Transposed Text Embedding (X2)
class VAE_Encoder(Model):
    def __init__(self, latent_dim):
        super(VAE_Encoder, self).__init__()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(64, activation='relu')
        self.z_mean = layers.Dense(latent_dim, name='z_mean')
        self.z_log_var = layers.Dense(latent_dim, name='z_log_var')
        self.sampling = Sampling()

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        z_mean = self.z_mean(x)
        z_log_var = self.z_log_var(x)
        z = self.sampling([z_mean, z_log_var])
        return z, z_mean, z_log_var

# FeedForward Network
class FeedForwardNetwork(Model):
    def __init__(self):
        super(FeedForwardNetwork, self).__init__()
        self.conv1 = layers.Conv1D(32, 3, activation='relu')
        self.pool1 = layers.MaxPooling1D(pool_size=2)
        self.conv2 = layers.Conv1D(64, 3, activation='relu')
        self.pool2 = layers.MaxPooling1D(pool_size=2)
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  # Joint Latent Dimension

    def call(self, inputs):
        if len(inputs.shape) == 2:  # Expand for 1D Convolution
            inputs = tf.expand_dims(inputs, axis=-1)
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)

# ConvDecoder for Image Reconstruction
class ConvDecoder(Model):
    def __init__(self):
        super(ConvDecoder, self).__init__()
        self.dense1 = layers.Dense(150, activation='relu')
        self.dense2 = layers.Dense(100, activation='relu')
        self.output_layer = layers.Dense(256 * 256 * 3, activation='sigmoid')  # Reshape to Image

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.output_layer(x)
        return tf.reshape(x, (-1, 256, 256, 3))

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

# VAE Decoder for X2 Reconstruction
class VAE_Decoder(Model):
    def __init__(self, latent_dim, output_dim):
        super(VAE_Decoder, self).__init__()
        self.dense1 = layers.Dense(64, activation='relu')
        self.dense2 = layers.Dense(128, activation='relu')
        self.output_layer = layers.Dense(output_dim, activation='sigmoid')

    def call(self, z):
        x = self.dense1(z)
        x = self.dense2(x)
        return self.output_layer(x)
    
    
# Phase1Model - Handles X0 and X1
class Phase1Model(Model):
    def __init__(self):
        super(Phase1Model, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vanilla_encoder = VanillaEncoder()
        self.feed_forward = FeedForwardNetwork()
        self.conv_decoder = ConvDecoder()
        self.vanilla_decoder = VanillaDecoder()
        
        # Create the encoder model
        X0_input = tf.keras.Input(shape=(256, 256, 3))  # Example shape for images
        X1_input = tf.keras.Input(shape=(300,))        # Example shape for text embeddings

        X0_features = self.conv_encoder(X0_input)
        X1_features = self.vanilla_encoder(X1_input)
        joint_representation = self.feed_forward(X0_features + X1_features)

        # Define the encoder as a standalone model
        self.encoder = tf.keras.Model(inputs=[X0_input, X1_input], outputs=joint_representation)

    def call(self, inputs):
        X0, X1 = inputs

        # Encoders
        X0_features = self.conv_encoder(X0)
        X1_features = self.vanilla_encoder(X1)

        # Fusion and Feedforward
        joint_representation = self.feed_forward(X0_features + X1_features)

        # Decoders
        X0_prime = self.conv_decoder(joint_representation)
        X1_prime = self.vanilla_decoder(X1_features)

        return X0_prime, X1_prime
    
    
# Phase2Model - Full Implementation
class Phase2Model(Model):
    def __init__(self):
        super(Phase2Model, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vanilla_encoder = VanillaEncoder()
        self.vae_encoder = VAE_Encoder(latent_dim=300)
        self.feed_forward = FeedForwardNetwork()
        self.conv_decoder = ConvDecoder()
        self.vanilla_decoder = VanillaDecoder()
        self.vae_decoder = VAE_Decoder(latent_dim=300, output_dim=300)
        self.resize_dense = layers.Dense(300, activation='relu')  # Resizer
        
        # Define the encoder as a standalone model
        X0_input = tf.keras.Input(shape=(256, 256, 3))
        X1_input = tf.keras.Input(shape=(300,))
        X2_input = tf.keras.Input(shape=(300,))

        X0_features = self.conv_encoder(X0_input)
        X1_features = self.vanilla_encoder(X1_input)
        X2_latent, _, _ = self.vae_encoder(X2_input)

        combined = layers.concatenate([X0_features, X1_features])
        joint_representation = self.feed_forward(combined)

        self.encoder = tf.keras.Model(inputs=[X0_input, X1_input, X2_input], outputs=joint_representation)


    def call(self, inputs):
        X0, X1, X2 = inputs
        
        # Encoders
        X0_features = self.conv_encoder(X0)
        X1_features = self.vanilla_encoder(X1)
        X2_latent, X2_mean, X2_log_var = self.vae_encoder(X2)
        
         # Concatenate Encodings
        combined = layers.concatenate([X0_features, X1_features])
        joint_representation = self.feed_forward(combined)
        
        # Decoders
        X0_prime = self.conv_decoder(joint_representation)
        X1_prime = self.vanilla_decoder(X1_features)
        X2_prime = self.vae_decoder(X2_latent)
        
        # Element-wise Multiplication
        X1_double_prime = layers.multiply([joint_representation, X2_latent])
        
        return X0_prime, X1_prime, X2_prime, X1_double_prime
