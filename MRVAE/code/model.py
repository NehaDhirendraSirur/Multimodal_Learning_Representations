import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras import backend as K

# Sampling Layer for VAE
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# VAE Encoder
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

# VAE Decoder
class VAE_Decoder(Model):
    def __init__(self, latent_dim, output_dim):
        super(VAE_Decoder, self).__init__()
        self.dense1 = layers.Dense(64, activation='relu')
        self.dense2 = layers.Dense(128, activation='relu')
        self.output_layer = layers.Dense(output_dim, activation='sigmoid')  # Output dimension matches input

    def call(self, z):
        x = self.dense1(z)
        x = self.dense2(x)
        return self.output_layer(x)

# Convolutional Encoder for Images
class ConvEncoder(Model):
    def __init__(self):
        super(ConvEncoder, self).__init__()
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu')
        self.pool1 = layers.MaxPooling2D(pool_size=(2, 2))
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu')
        self.pool2 = layers.MaxPooling2D(pool_size=(2, 2))
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  # Final embedding dimension

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)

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

# FeedForward Network
class FeedForwardNetwork(Model):
    def __init__(self):
        super(FeedForwardNetwork, self).__init__()
        self.conv1 = layers.Conv1D(32, 3, activation='relu')
        self.pool1 = layers.MaxPooling1D(pool_size=2)
        self.conv2 = layers.Conv1D(64, 3, activation='relu')
        self.pool2 = layers.MaxPooling1D(pool_size=2)
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(300, activation='relu')  # Final dimensionality for joint representation

    def call(self, inputs):
        if len(inputs.shape) == 2:
            inputs = tf.expand_dims(inputs, axis=-1)
        
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.dense(x)

# Phase 1 Model with VAE and ConvAutoencoder
class Phase1Model_VAE(Model):
    def __init__(self):
        super(Phase1Model_VAE, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vae_encoder = VAE_Encoder(latent_dim=300)
        self.vae_decoder = VAE_Decoder(latent_dim=300, output_dim=300)
        self.feed_forward = FeedForwardNetwork()
        self.image_decoder = ConvDecoder()

    def call(self, inputs):
        X0, X1 = inputs

        # Encode Image
        X0_features = self.conv_encoder(X0)

        # VAE Encoding for Text
        X1_latent, X1_mean, X1_log_var = self.vae_encoder(X1)

        # Concatenate Image and Text Encodings
        combined = layers.concatenate([X0_features, X1_latent])

        # Joint Representation
        joint_representation = self.feed_forward(combined)

        # Decode
        X0_prime = self.conv_decoder(joint_representation)  # Reconstruct image
        X1_prime = self.vae_decoder(X1_latent)  # Reconstruct text

        return X0_prime, X1_prime

# Phase 2 Model with VAE and ConvAutoencoder
class Phase2Model_VAE(Model):
    def __init__(self):
        super(Phase2Model_VAE, self).__init__()
        self.conv_encoder = ConvEncoder()
        self.vae_encoder = VAE_Encoder(latent_dim=300)
        self.vae_decoder = VAE_Decoder(latent_dim=300, output_dim=300)
        self.feed_forward = FeedForwardNetwork()
        self.conv_decoder = ConvDecoder()

        # Layers for resizing
        self.X2_resizer = layers.Dense(300, activation='relu')
        self.X0_resizer = layers.Dense(300, activation='relu')

    def call(self, inputs):
        X0, X1, X2 = inputs

        # Resize X2
        X2 = self.X2_resizer(X2)

        # Encode Image
        X0_features = self.conv_encoder(X0)
        X0_features = self.X0_resizer(X0_features)

        # VAE Encoding for Text
        X1_latent, X1_mean, X1_log_var = self.vae_encoder(X1)
        X2_latent, X2_mean, X2_log_var = self.vae_encoder(X2)

        # Concatenate Encodings
        combined = layers.concatenate([X0_features, X1_latent])
        joint_representation = self.feed_forward(combined)

        # Decode
        X0_prime = self.conv_decoder(joint_representation)
        X1_prime = self.vae_decoder(X1_latent)
        X2_prime = self.vae_decoder(X2_latent)

        # Element-wise Multiplication
        X1_double_prime = layers.multiply([joint_representation, X2_latent])

        return X0_prime, X1_prime, X2_prime, X1_double_prime
