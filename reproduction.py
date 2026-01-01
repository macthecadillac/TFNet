import os
import random
import time

import torch
from torch import nn, optim
from torch.utils import data
import numpy as np
from scipy import fft


class TurbulentFlowNet(torch.nn.Module):

    def __init__(self, in_timesteps, dimensions, moving_avg_len,
                 dropout_rate):
        super().__init__()
        # in_timesteps is the number of timesteps we include in each batch
        self.in_timesteps = in_timesteps
        self.dimensions = dimensions
        self.dropout_rate = dropout_rate
        self.mv_avg_len = moving_avg_len

        self.encode_layer1 = self.encoder_layer(in_timesteps * dimensions, 64)
        self.encode_layer2 = self.encoder_layer(64, 128)
        self.encode_layer3 = self.encoder_layer(128, 256)
        self.encode_layer4 = self.encoder_layer(256, 512)

        self.decode_layer4 = self.decoder_layer(512, 256)
        self.decode_layer3 = self.decoder_layer(256, 128)
        self.decode_layer2 = self.decoder_layer(128, 64)
        self.decode_layer1 = self.decoder_layer(64, 32)

        self.output_layer = nn.Conv2d(32 + dimensions * in_timesteps,
                                      dimensions,
                                      kernel_size=3,
                                      padding=1)

        self.temporal_weights = nn.Parameter(torch.ones(moving_avg_len),
                                             requires_grad=True).to(device)
        self.spatial_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)

    def encoder_layer(self, in_channel, out_channel):
        return nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(self.dropout_rate)
        )

    def decoder_layer(self, in_channel, out_channel):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channel, out_channel, kernel_size=4, stride=2,
                               padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def encoder(self, field):
        enc1 = self.encode_layer1(field)
        enc2 = self.encode_layer2(enc1)
        enc3 = self.encode_layer3(enc2)
        enc4 = self.encode_layer4(enc3)
        return enc1, enc2, enc3, enc4

    def forward(self, u):
        # u_channels should be 2
        batch_size, u_timesteps, u_channels, _, _ = u.shape
        assert u_timesteps == self.in_timesteps + self.mv_avg_len - 1
        # For the spatial filter, we don't care about the directionality of the
        # fields. We flatten out the feature channels into the batches
        uv = u.reshape(batch_size * u_timesteps * u_channels, 1, 64, 64)
        uv_LES_scale = self.spatial_filter(uv)
        u_LES_scale = uv_LES_scale.reshape(batch_size, u_timesteps, u_channels, 64, 64)
        u_small = (u - u_LES_scale)[:, -self.in_timesteps:, :, :, :]

        # we perform a weighted average of the velocity field over time
        u_mean = self.temporal_weights[0] * u_LES_scale[:, :self.in_timesteps, :, :, :]
        for i in range(1, self.mv_avg_len):
            u_mean += self.temporal_weights[i] * u_LES_scale[:, i:i + self.in_timesteps, :, :, :]

        u_fast = u_LES_scale[:, -self.in_timesteps:, :, :, :] - u_mean

        # reshape before feeding to U-Net
        u_mean_ = u_mean.reshape(batch_size, self.in_timesteps * u_channels, 64, 64)
        u_small_ = u_small.reshape(batch_size, self.in_timesteps * u_channels, 64, 64)
        u_fast_ = u_fast.reshape(batch_size, self.in_timesteps * u_channels, 64, 64)

        u_mean_enc1, u_mean_enc2, u_mean_enc3, u_mean_enc4 = self.encoder(u_mean_)
        u_small_enc1, u_small_enc2, u_small_enc3, u_small_enc4 = self.encoder(u_small_)
        u_fast_enc1, u_fast_enc2, u_fast_enc3, u_fast_enc4 = self.encoder(u_fast_)

        layer3 = self.decode_layer4(u_mean_enc4 + u_small_enc4 + u_fast_enc4)
        layer2 = self.decode_layer3(u_mean_enc3 + u_small_enc3 + u_fast_enc3 + layer3)
        layer1 = self.decode_layer2(u_mean_enc2 + u_small_enc2 + u_fast_enc2 + layer2)
        layer0 = self.decode_layer1(u_mean_enc1 + u_small_enc1 + u_fast_enc1 + layer1)

        u_out = u.reshape(batch_size, u_timesteps * u_channels, 64, 64)
        u_out_sub = u_out[:, -self.in_timesteps * self.dimensions:, :, :]
        return self.output_layer(torch.cat((u_out_sub, layer0), 1))


class Frames(data.Dataset):

    def __init__(self, data_dir, file_indices, in_timesteps, out_timesteps,
                 start_position):
        self.data_dir = data_dir
        self.file_indices = list(file_indices)
        self.in_timesteps = in_timesteps
        self.out_timesteps = out_timesteps
        self.start_position = start_position

    def __len__(self):
        return len(self.file_indices)

    def __getitem__(self, index):
        findex = self.file_indices[index]
        fname = "sample_{}.pt".format(findex)
        path = os.path.join(self.data_dir, fname)
        data = torch.load(path)
        x = data[self.start_position:self.start_position + self.in_timesteps].float()
        y_start = self.start_position + self.in_timesteps
        y = data[y_start:y_start + self.out_timesteps].float()
        return x, y


class NonZeroDivergenceLoss(nn.Module):

    def __init__(self, batch_size, n_timesteps):
        super().__init__()
        self.loss_function = nn.MSELoss()
        self.div = torch.zeros((batch_size, 2, 64, 64), requires_grad=False)
        self.zeros = torch.zeros((batch_size, 64, 64), requires_grad=False)

    def divergence(self, field):
        """
        dim is the dimension. dim == 0 for x, dim == 1 for y
        This implementation follows the algorithm described in the Matlab
        documentation and is slightly different from the implementation in the
        original code.
        """
        bs = field.shape[0]
        dx = 1
        # interior diff
        self.div[:bs, 0, :, 1:-1] = 0.5 * torch.diff(field[:, 0, :, :], n=2, dim=2)
        self.div[:bs, 1, 1:-1, :] = 0.5 * torch.diff(field[:, 1, :, :], n=2, dim=1)
        # edge diff
        self.div[:bs, 0, :, :1] = torch.diff(field[:, 0, :, :2], n=1, dim=2)
        self.div[:bs, 1, :1, :] = torch.diff(field[:, 1, :2, :], n=1, dim=1)
        self.div /= dx
        return torch.sum(self.div, dim=1)

    def forward(self, field):
        self.div.zero_()
        bs = field.shape[0]
        with torch.no_grad():
            divergence = self.divergence(field)
        return self.loss_function(divergence[:bs, :, :], self.zeros[:bs, :, :])


class Runner:

    def __init__(self, training_set, validation_set, testing_set, batch_size,
                 output_length, model, phys_pnlty, learning_rate, decay_rate,
                 device):
        self.batch_size = batch_size
        self.output_length = output_length
        self.device = device
        self.train_dataloader = data.DataLoader(training_set,
                                                batch_size=batch_size,
                                                shuffle=True,
                                                num_workers=2)
        self.validation_dataloader = data.DataLoader(validation_set,
                                                     batch_size=batch_size,
                                                     shuffle=False,
                                                     num_workers=2)
        self.testing_dataloader = data.DataLoader(testing_set,
                                                  batch_size=batch_size,
                                                  shuffle=False,
                                                  num_workers=2)
        self.model = model
        self.loss_function = nn.MSELoss()
        self.phys_pnlty = phys_pnlty
        self.div_loss = NonZeroDivergenceLoss(batch_size, 26)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1,
                                                   gamma=decay_rate)

    def run(self, n_epoch):
        training_rmse = []
        validation_rmse = []
        min_rmse = np.inf
        for i in range(n_epoch):
            start_time = time.time()
            self.model.train()
            training_rmse.append(self.train_epoch())

            self.model.eval()
            rmse, preds, trues = self.eval_epoch()
            validation_rmse.append(rmse)
            min_rmse = min(min_rmse, rmse)
            print("Epoch {}: RMSE_t = {}, RMSE_v = {}. Elapsed: {}s".format(
                  i,
                  round(training_rmse[-1], 3),
                  round(rmse, 3),
                  round(time.time() - start_time, 2)))
            if len(training_rmse) > 100 and np.mean(validation_rmse[-5:]) >= np.mean(validation_rmse[-10:-5]):
                break
            self.scheduler.step()
        test_trues, test_predictions = self.test_epoch()
        self.save(test_trues, test_predictions)

    def _inner_loop(self, xs, ys, physical_penalty=True):
        # xs dims: batch_size x in_timesteps x dim x H x W
        # ys dims: batch_size x out_timesteps x dim x H x W
        loss = 0
        ys_ = np.zeros(ys.shape)
        for i, y in enumerate(ys.transpose(0, 1)):
            y_ = self.model(xs)
            # use the prediction from this step as one of the inputs of the
            # next step
            xs = torch.cat([xs[:, 1:, :, :, :], y_.unsqueeze(1)], dim=1)
            loss += self.loss_function(y_, y)
            if physical_penalty:
                loss += self.phys_pnlty * self.div_loss(y_)
            ys_[:, i, :, :, :] = y_.cpu().data.numpy()
        mse = loss.item() / ys.shape[1]
        print("input shape", xs.shape)
        print("output shape", ys_.shape)
        import sys
        sys.exit()
        return loss, mse, ys_

    def train_epoch(self):
        n = len(self.train_dataloader)
        mses = 0
        for xs, ys in self.train_dataloader:
            loss, mse, _ = self._inner_loop(xs.to(self.device),
                                            ys.to(self.device))
            mses += mse
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return np.round(np.sqrt(mses / n), 5)

    def eval_epoch(self):
        n = len(self.validation_dataloader)
        mses = 0
        trues = []
        predictions = []
        with torch.no_grad():
            for xs, ys in self.validation_dataloader:
                _, mse, ys_ = self._inner_loop(xs.to(self.device),
                                               ys.to(self.device))
                mses += mse
                trues.append(ys.cpu().data.numpy())
                predictions.append(ys_)
            mses = np.round(np.sqrt(mses / n), 5)
        trues = np.concatenate(trues, axis=0)
        predictions = np.concatenate(predictions, axis=0)
        return mses, trues, predictions

    def test_epoch(self):
        trues = []
        predictions = []
        with torch.no_grad():
            for xs, ys in self.testing_dataloader:
                loss, _, ys_ = self._inner_loop(xs.to(self.device),
                                                ys.to(self.device),
                                                physical_penalty=False)
                trues.append(ys.cpu().data.numpy())
                predictions.append(ys_)
        trues = np.concatenate(trues, axis=0)
        predictions = np.concatenate(predictions, axis=0)
        return trues, predictions

    @staticmethod
    def _divergence(field):
        bs = field.shape[0]
        dx = 1
        ret = np.zeros_like(field)
        # interior diff
        ret[:bs, 0, :, 1:-1] = 0.5 * np.diff(field[:, 0, :, :], n=2, axis=2)
        ret[:bs, 1, 1:-1, :] = 0.5 * np.diff(field[:, 1, :, :], n=2, axis=1)
        # edge diff
        ret[:bs, 0, :, :1] = np.diff(field[:, 0, :, :2], n=1, axis=2)
        ret[:bs, 1, :1, :] = np.diff(field[:, 1, :2, :], n=1, axis=1)
        ret /= dx
        return np.sum(ret, axis=1)

    @staticmethod
    def _time_mean(coeffs, wave_numbers, bin_size=1e-16):
        indices = np.argsort(wave_numbers.flatten())
        κs = wave_numbers.flatten()[indices]
        fs = coeffs.mean(axis=0).flatten()[indices]
        κs_dedup = [κs[0]]
        fs_dedup = [fs[0]]
        for f, κ in zip(fs, κs):
            if abs(κ - κs_dedup[-1]) > bin_size:
                κs_dedup.append(κ)
                fs_dedup.append(f)
            else:
                fs_dedup[-1] += f
        κs_dedup = np.array(κs_dedup)
        fs_dedup = np.array(fs_dedup)
        # nonzero = fs_dedup > 1e-16
        # return fs_dedup[nonzero], κs_dedup[nonzero]
        return fs_dedup, κs_dedup

    @staticmethod
    def _energy_spectra(field):
        u_k = fft.fft2(field[:, :, 0, :, :], norm="ortho")  # last two axes are FFT'ed
        v_k = fft.fft2(field[:, :, 1, :, :], norm="ortho")
        E_k = 0.5 * (u_k * u_k.conj() + v_k * v_k.conj()).real
        ks, ls = np.meshgrid(fft.fftfreq(64) * 64, fft.fftfreq(64) * 64)
        κs = np.sqrt(ks * ks + ls * ls)
        bin_size = 0.5
        E_k_dedup, κs_dedup = Runner._time_mean(E_k, κs, bin_size)
        mag = E_k_dedup.shape[0] / (E_k.shape[1] * E_k.shape[2])
        norm = mag / 4096
        E_k_dedup *= norm
        return E_k_dedup, κs

    def save(self, trues, predictions):
        rmse_curve = np.sqrt(np.mean((predictions - trues) ** 2,
                             axis=(0, 2, 3, 4)))
        divergences = Runner._divergence(predictions)
        spectra = Runner._energy_spectra(predictions)
        torch.save({
            'predictions': predictions[::60],
            'trues': trues[::60],
            'rmse_curve': rmse_curve,
            'divergences': divergences,
            'spectra': spectra
        }, 'model-p.pt')


if __name__ == "__main__":
    for module, dev in {torch.cuda: 'cuda:0', torch.mps: 'mps'}.items():
        if module.is_available():
            device = torch.device(dev)
            break
    else:
        device = torch.device('cpu')

    data_dir = 'rbc_data'
    batch_size = 64
    in_timesteps = 26
    out_timesteps = 6
    moving_avg_len = 6
    dimensions = 2
    in_len = in_timesteps + moving_avg_len - 1
    # start_pos = 0
    start_pos = 14
    phys_pnlty = 0.001
    learning_rate = 0.005
    decay_rate = 0.9
    dropout_rate = 0
    n_epoch = 1

    seed = 0

    random.seed(seed)  # python random generator
    np.random.seed(seed)  # numpy random generator

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    training_set = Frames(data_dir, list(range(0, 6000)),
                          in_len, out_timesteps, start_pos)
    validation_set = Frames(data_dir, list(range(6000, 7700)),
                            in_len, out_timesteps, start_pos)
    testing_set = Frames(data_dir, list(range(7700, 9800)),
                         in_len, out_timesteps, start_pos)

    model = TurbulentFlowNet(in_timesteps, dimensions, moving_avg_len,
                             dropout_rate).to(device)

    runner = Runner(training_set, validation_set, testing_set, batch_size,
                    out_timesteps, model, phys_pnlty, learning_rate, decay_rate,
                    device)
    runner.run(n_epoch)
