import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import os
import cv2
import tensorflow as tf
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, AveragePooling2D,
    Input, Embedding, LSTM, GRU, Concatenate, Add,
    BatchNormalization, Dropout, Lambda
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.translate.bleu_score import sentence_bleu
from tqdm import tqdm
from tensorflow.keras.models import Model


from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.applications.densenet import DenseNet121, preprocess_input
from skimage.transform import resize
from PIL import Image




t1 = joblib.load('t1.pickle')
chexnet_weights = "./chexnet_weights/brucechou1983_CheXNet_Keras_0.3.0_weights.h5"
full_model_path = "./model_caption/model_epoch_35.keras"

imp1 = {}
imp2 = {}
for key,value in t1.word_index.items():
  imp1[value] = key
  imp2[key] = value


@tf.keras.utils.register_keras_serializable()
class Encoder(tf.keras.Model):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense = Dense(self.units, name='Enc_dense')

    def call(self, img):
        enc_out = self.dense(img)
        return enc_out

    def initialize_states(self, batch_size_tensor):
        batch_size = tf.shape(batch_size_tensor)[0]
        return tf.zeros((batch_size, self.units))

    def get_config(self):
        return {"units": self.units}

    @classmethod
    def from_config(cls, config):
        return cls(**config)



@tf.keras.utils.register_keras_serializable()
class Attention(tf.keras.layers.Layer):
    def __init__(self, att_units, **kwargs):
        super().__init__(**kwargs)
        self.att_units = att_units
        self.w1 = Dense(att_units)
        self.w2 = Dense(att_units)
        self.v = Dense(1)
        self.last_attention = None

    def call(self, decoder_hidden_state, encoder_output):
        decoder_hidden_state = tf.expand_dims(decoder_hidden_state, axis=1)
        score = self.v(tf.nn.tanh(self.w1(decoder_hidden_state) + self.w2(encoder_output)))
        attention_weights = tf.nn.softmax(score, axis=1)

        self.last_attention = attention_weights

        context_vector = attention_weights * encoder_output
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

    def get_config(self):
        return {"att_units": self.att_units}

    @classmethod
    def from_config(cls, config):
        return cls(**config)



embedding_matrix = np.load("./embedding/embedding_matrix.npy")
@tf.keras.utils.register_keras_serializable()
class OneStepDecoder(tf.keras.Model):
    def __init__(self, tar_vocab_size, embedding_dim, input_length, dec_units, att_units, **kwargs):
        super().__init__(**kwargs)
        self.tar_vocab_size = tar_vocab_size
        self.embedding_dim = embedding_dim
        self.input_length = input_length
        self.dec_units = dec_units
        self.att_units = att_units

        # Embedding + regularization
        self.dec_emb = Embedding(
            input_dim=tar_vocab_size,
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            trainable=False,
            mask_zero=True,
            embeddings_regularizer=tf.keras.regularizers.L2(1e-6)
        )
        self.emb_dropout = Dropout(0.25)
        self.emb_noise = tf.keras.layers.GaussianNoise(0.01)

        # Attention
        self.attention = Attention(att_units)
        self.multihead = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=att_units)

        # Normalization + Residual
        self.norm1 = tf.keras.layers.LayerNormalization()
        self.norm2 = tf.keras.layers.LayerNormalization()

        # Decoder GRU
        self.dec_gru = GRU(dec_units, return_sequences=True, return_state=True)

        # Output projection
        self.out_dense = Dense(tar_vocab_size)

        # Internal dropout
        self.d1 = Dropout(0.3)
        self.d2 = Dropout(0.3)
        self.d3 = Dropout(0.3)

    def call(self, input_to_decoder, encoder_output, state_h):
    # ------------------------------
    # 1) Embedding + noise + dropout
    # ------------------------------
        x = self.dec_emb(input_to_decoder)       # (batch, 1, emb_dim)
        x = self.emb_noise(x)
        x = self.emb_dropout(x)
        x = self.d1(x)

    # ------------------------------
    # 2) Attention
    # ------------------------------
        context_vector, _ = self.attention(state_h, encoder_output)  # (batch, enc_units)

    # Đảm bảo encoder_output là rank 3 cho MultiHeadAttention
        if len(encoder_output.shape) == 2:
            encoder_output = tf.expand_dims(encoder_output, 1)  # (batch, 1, enc_units)

    # Multi-head attention
        mh = self.multihead(
            query=tf.expand_dims(state_h, 1),  # (batch, 1, dec_units)
            key=encoder_output,                 # (batch, seq_len, enc_units)
            value=encoder_output                # (batch, seq_len, enc_units)
        )
        mh = tf.squeeze(mh, 1)  # (batch, enc_units)

    # Kết hợp context attention và multihead
        context = context_vector + mh          # (batch, enc_units)

    # ------------------------------
    # 3) Concat context + embedding
    # ------------------------------
        combined = tf.concat([tf.expand_dims(context, 1), x], -1)  # (batch, 1, enc+emb)
        combined = self.norm1(combined)
        combined = self.d2(combined)

    # ------------------------------
    # 4) GRU
    # ------------------------------
        gru_out, hs = self.dec_gru(combined, initial_state=state_h)  # (batch, 1, dec_units)
        gru_out = self.d3(tf.reshape(gru_out, (-1, gru_out.shape[2])))  # (batch, dec_units)

    # ------------------------------
    # 5) Residual + Norm
    # ------------------------------
        residual = self.norm2(gru_out)

    # ------------------------------
    # 6) Output Dense
    # ------------------------------
        output = self.out_dense(residual)  # (batch, tar_vocab_size)

        return output, hs

    def get_config(self):
        return {
            "tar_vocab_size": self.tar_vocab_size,
            "embedding_dim": self.embedding_dim,
            "input_length": self.input_length,
            "dec_units": self.dec_units,
            "att_units": self.att_units
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)




@tf.keras.utils.register_keras_serializable()
class Decoder(tf.keras.Model):
    def __init__(self, out_vocab_size, embedding_dim, input_length, dec_units, att_units, **kwargs):
        super().__init__(**kwargs)
        self.out_vocab_size = out_vocab_size
        self.embedding_dim = embedding_dim
        self.input_length = input_length
        self.dec_units = dec_units
        self.att_units = att_units

        self.onestep = OneStepDecoder(out_vocab_size, embedding_dim, input_length, dec_units, att_units)

        self.norm_out = tf.keras.layers.LayerNormalization()
        
    def call(self, input_to_decoder, encoder_output, decoder_hidden_state):
        batch_size, seq_len = input_to_decoder.shape
        all_outputs = tf.TensorArray(tf.float32, size=seq_len)
        for t in range(seq_len):
            op, decoder_hidden_state = self.onestep(input_to_decoder[:, t:t+1], encoder_output, decoder_hidden_state)
            op = self.norm_out(op)
            all_outputs = all_outputs.write(t, op)
        return tf.transpose(all_outputs.stack(), [1, 0, 2])

    def get_config(self):
        return {
            "out_vocab_size": self.out_vocab_size,
            "embedding_dim": self.embedding_dim,
            "input_length": self.input_length,
            "dec_units": self.dec_units,
            "att_units": self.att_units
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)




@tf.keras.utils.register_keras_serializable()
class encoder_decoder(tf.keras.Model):
    def __init__(self, out_vocab_size, embedding_size_d, input_length_d, lstm_size_d, att_units, batch_size, units, **kwargs):
        super().__init__(**kwargs)
        self.out_vocab_size = out_vocab_size
        self.embedding_size_d = embedding_size_d
        self.input_length_d = input_length_d
        self.lstm_size_d = lstm_size_d
        self.att_units = att_units
        self.batch_size = batch_size
        self.units = units

        self.encoder = Encoder(units)
        self.decoder = Decoder(out_vocab_size, embedding_size_d, input_length_d, lstm_size_d, att_units)

    def call(self, data):
        enc_input, dec_input = data
        encoder_h = self.encoder.initialize_states(enc_input)
        encoder_output = self.encoder(enc_input)
        return self.decoder(dec_input, encoder_output, encoder_h)

    def get_config(self):
        return {
            "out_vocab_size": self.out_vocab_size,
            "embedding_size_d": self.embedding_size_d,
            "input_length_d": self.input_length_d,
            "lstm_size_d": self.lstm_size_d,
            "att_units": self.att_units,
            "batch_size": self.batch_size,
            "units": self.units
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')
def loss_function(real, pred):
    mask = tf.cast(tf.math.not_equal(real, 0), dtype=pred.dtype)
    loss_ = loss_object(real, pred)
    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask
    return tf.reduce_mean(loss_)



model_1 = tf.keras.models.load_model(
        full_model_path,
        custom_objects={
            "Encoder": Encoder,
            "Decoder": Decoder,
            "OneStepDecoder": OneStepDecoder,
            "Attention": Attention,
            "encoder_decoder": encoder_decoder,
            "loss_function": loss_function
        }
    )










def beam_search_super_caption(
    model,
    image_vec,
    tokenizer,
    idx_to_word,
    beam_width=5,
    max_len=76,
    top_p=0.9,
    temperature=1.0,
    alpha=0.7,               # length normalization
    repetition_penalty=1.15,
    coverage_penalty=0.15,   # Bengio coverage
    ngram_block=3,
    medical_boost=None
):

    if medical_boost is None:
        #medical_boost = {
        #    "pneumonia": 1.3, "opacity": 1.2,
        #    "effusion": 1.25, "normal": 1.4
        #}

        medical_boost = {
            "pneumonia": 1.3, "normal": 1.4
        }

    start_token = tokenizer.word_index["<start>"]
    end_token   = tokenizer.word_index["<end>"]

    # -------- Encoder --------
    encoder_input  = tf.convert_to_tensor(image_vec, dtype=tf.float32)
    encoder_state  = model.encoder.initialize_states(encoder_input)
    encoder_output = model.encoder(encoder_input)
    enc_len        = encoder_output.shape[1]

    # beam = (seq, hidden_state, log_prob, coverage)
    beams = [
        ([start_token], encoder_state, 0.0, np.zeros(enc_len, dtype=np.float32))
    ]

    finished = []

    for step in range(max_len):

        candidates = []

        for seq, state, log_prob, coverage in beams:

            last = seq[-1]
            if last == end_token:
                finished.append((seq, state, log_prob))
                continue

            # ---- Decoder step ----
            dec_input = tf.expand_dims([last], 0)
            logits, new_state = model.decoder.onestep(
                dec_input,
                encoder_output,
                state
            )

            logits = logits[0] / temperature
            probs = tf.nn.softmax(logits).numpy()

            # -------- Repetition Penalty --------
            for t in seq:
                probs[t] /= repetition_penalty

            # -------- Medical Boost --------
            for w, boost in medical_boost.items():
                if w in tokenizer.word_index:
                    probs[tokenizer.word_index[w]] *= boost

            probs = probs / probs.sum()

            # -------- Nucleus Sampling (Top-p) --------
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cumsum = np.cumsum(sorted_probs)

            mask = cumsum <= top_p
            if not mask.any():
                mask[0] = True

            nucleus_idx   = sorted_idx[mask]
            nucleus_probs = sorted_probs[mask]
            nucleus_probs /= nucleus_probs.sum()

            # chọn top beam_width
            top_k = min(beam_width, len(nucleus_idx))
            top_idx = nucleus_idx[:top_k]
            top_prob = nucleus_probs[:top_k]

            # -------- Attention (rút từ OneStepDecoder) --------
            att_weights = model.decoder.onestep.attention.last_attention.numpy().reshape(-1)
            new_cov = coverage + att_weights

            # ---- expand beams ----
            for token, p in zip(top_idx, top_prob):

                # -------- N-gram blocking --------
                if len(seq) >= ngram_block:
                    if seq[-(ngram_block-1):] == seq[-(ngram_block-1):] + [token]:
                        continue

                new_seq = seq + [token]

                # log-prob
                new_log_prob = log_prob + np.log(p + 1e-12)

                # -------- Coverage penalty (Bengio 2016) --------
                cov_pen = coverage_penalty * np.sum(
                    np.log(np.minimum(new_cov + 1e-6, 1.0))
                )
                final_lp = new_log_prob + cov_pen

                candidates.append((new_seq, new_state, final_lp, new_cov))

        if not candidates:
            break

        # -------- Length penalty --------
        def len_penalty(L):
            return ((5 + L) ** alpha) / (6 ** alpha)

        beams = sorted(
            candidates,
            key=lambda x: x[2] / len_penalty(len(x[0])),
            reverse=True
        )[:beam_width]

    # chọn best sequence
    if finished:
        finished = sorted(
            finished,
            key=lambda x: x[2] / (((5 + len(x[0])) ** alpha) / (6 ** alpha)),
            reverse=True
        )
        best_seq = finished[0][0]
    else:
        best_seq = beams[0][0]

    # convert to caption
    words = []
    for idx in best_seq:
        w = idx_to_word[idx]
        if w not in ["<start>", "<end>"]:
            words.append(w)

    return " ".join(words)





def beam_search_caption(image_vec, beam_width=5, max_len=76):
    start = t1.word_index["<start>"]
    end   = t1.word_index["<end>"]

    # Encode 1 ảnh
    enc_out = model_1.encoder(image_vec)
    state   = model_1.encoder.initialize_states(image_vec)

    # (sequence, state, log_prob)
    beams = [([start], state, 0.0)]
    finished = []

    for _ in range(max_len):
        new_beams = []

        for seq, st, score in beams:
            last_tok = seq[-1]

            # nếu kết thúc → giữ nguyên beam
            if last_tok == end:
                finished.append((seq, st, score))
                continue

            # one step
            inp = tf.expand_dims([last_tok], 0)   # (1,1)
            logits, new_state = model_1.decoder.onestep(inp, enc_out, st)

            # softmax → log prob
            log_probs = tf.nn.log_softmax(logits[0]).numpy()

            # chọn top-k
            top_k = np.argsort(log_probs)[-beam_width:]

            for tok in top_k:
                new_seq = seq + [tok]
                new_score = score + log_probs[tok]
                new_beams.append((new_seq, new_state, new_score))

        if not new_beams:
            break

        # chọn beam_width tốt nhất
        new_beams.sort(key=lambda x: x[2], reverse=True)
        beams = new_beams[:beam_width]

    # nếu có câu finished → chọn cái tốt nhất
    if finished:
        finished.sort(key=lambda x: x[2], reverse=True)
        best_seq = finished[0][0]
    else:
        best_seq = beams[0][0]

    # decode token → word
    caption = " ".join(
        imp1[t] for t in best_seq if imp1[t] not in ("<start>", "<end>")
    )
    return caption









chexnet_weights = r"./chexnet_weights/brucechou1983_CheXNet_Keras_0.3.0_weights.h5"

def load_chexnet(weights_path):
    # Base DenseNet121 pretrained → imagenet
    base = DenseNet121(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )

    x = base.output
    x = GlobalAveragePooling2D(name='avg_pool')(x)
    output = Dense(14, activation='sigmoid', name='predictions')(x)

    model = Model(inputs=base.input, outputs=output)
    model.load_weights(weights_path)

    print("Loaded CheXNet")
    return model


    
chexnet = load_chexnet(chexnet_weights)

feature_model = Model(
    inputs=chexnet.input,
    outputs=chexnet.get_layer("avg_pool").output
)

#Tiền xử lý ảnh cho model chuẩn đoán
def load_image(img_name):
    image = Image.open(img_name).convert("RGB")
    X = np.asarray(image)
    X = preprocess_input(X)
    X = resize(X, (224, 224, 3), anti_aliasing=True)
    X = np.expand_dims(X, axis=0)
    return np.asarray(X),image





def run_caption_on_image(img_paths1, img_paths2):

    print(f"\nInput image(s): img_paths1\n")
    
    # Show image(s)

    i1, img = load_image(img_paths1)   
    f1 = feature_model.predict(i1)

    if img_paths2 == None:
        i2,img2 = load_image(img_paths1)
    else:
        i2,img2 = load_image(img_paths2)

    f2 = feature_model.predict(i2)

    f1 = np.vstack(f1).astype(np.float32)
    f2 = np.vstack(f2).astype(np.float32)

    img_vec = np.concatenate((f1, f2), axis=1) 

    # Generate caption
    caption = beam_search_caption(img_vec, beam_width=5)
    return caption

