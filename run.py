import argparse
import torch
from exp.exp_main import Exp_Main, MODEL_REGISTRY
import random
import numpy as np

parser = argparse.ArgumentParser(description='PCTQNet for multivariate time series forecasting')

# random seed
parser.add_argument('--random_seed', type=int, default=2024, help='random seed')

# basic config
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='PCTQNet',
                    choices=tuple(MODEL_REGISTRY), help='forecasting model')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
parser.add_argument('--save_checkpoints', type=int, default=1, help='1: save best model checkpoint, 0: keep best model in memory only')
parser.add_argument('--save_result_files', type=int, default=1, help='1: save metrics/pred/true numpy files, 0: only append metrics to result.txt')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=0, help='start token length')  #fixed
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')

# PCTQNet
parser.add_argument('--cycle', type=int, default=24, help='cycle length')
parser.add_argument('--model_type', type=str, default='mlp', help='model type, options: [linear, mlp]')
parser.add_argument('--use_revin', type=int, default=1, help='1: use revin or 0: no revin')
parser.add_argument('--use_tq', type=int, default=1, help='1: use temporal query branch, 0: disable it')
parser.add_argument('--channel_aggre', type=int, default=1, help='1: use channel aggregation attention, 0: disable it')
parser.add_argument('--use_phase_calibration', type=int, default=1, help='1: use phase-calibrated K/V input, 0: use raw K/V input')
parser.add_argument('--use_phase_features', type=int, default=1, help='1: use Hilbert phase features in phase calibration, 0: keep amplitude features only')
parser.add_argument('--phase_transform', type=str, default='hilbert', choices=['hilbert', 'fourier', 'wavelet'],
                    help='oscillatory feature transform used in PCTQNet phase calibration')
parser.add_argument('--use_cycle_prior', type=int, default=1, help='1: use PCTQNet cycle prior residual, 0: disable it')
parser.add_argument('--cycle_prior_gate_bias', type=float, default=-2.9444, help='initial gate bias for PCTQNet cycle prior')
parser.add_argument('--cycle_prior_hidden', type=int, default=128, help='hidden size for lightweight PCTQNet cycle prior')
parser.add_argument('--cycle_prior_kernel', type=int, default=3, help='temporal conv kernel size for PCTQNet cycle prior')
parser.add_argument('--use_cycle_future_embedding', type=int, default=1, help='1: use future cycle index embedding in cycle prior, 0: use learnable step residual input')
parser.add_argument('--use_cycle_prior_gate', type=int, default=1, help='1: use channel-wise gate in cycle prior, 0: add prior residual directly')
# Model dimensions
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--dropout', type=float, default=0, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')

# Backbones used in the plugin experiments
parser.add_argument('--n_heads', type=int, default=8)
parser.add_argument('--e_layers', type=int, default=2)
parser.add_argument('--d_ff', type=int, default=2048)
parser.add_argument('--factor', type=int, default=1)
parser.add_argument('--activation', type=str, default='gelu')
parser.add_argument('--output_attention', action='store_true')
parser.add_argument('--individual', type=int, default=0)
parser.add_argument('--fc_dropout', type=float, default=0.05)
parser.add_argument('--head_dropout', type=float, default=0.0)
parser.add_argument('--patch_len', type=int, default=16)
parser.add_argument('--stride', type=int, default=8)
parser.add_argument('--padding_patch', type=str, default='end')
parser.add_argument('--revin', type=int, default=0)
parser.add_argument('--affine', type=int, default=0)
parser.add_argument('--subtract_last', type=int, default=0)
parser.add_argument('--decomposition', type=int, default=0)
parser.add_argument('--kernel_size', type=int, default=25)

# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=30, help='train epochs')
parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='mse', help='loss function')
parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

# GPU
parser.add_argument('--use_gpu', type=int, choices=(0, 1), default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1', help='device ids of multile gpus')



def main():
    args = parser.parse_args()

    # random seed
    fix_seed = args.random_seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)


    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main


    if args.is_training:
        for ii in range(args.itr):

            # setting record of experiments
            setting = '{}_{}_{}_ft{}_sl{}_pl{}_cycle{}_cp{}_cph{}_cpk{}_cpg{}_seed{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.pred_len,
                args.cycle,
                args.use_cycle_prior,
                args.cycle_prior_hidden,
                args.cycle_prior_kernel,
                args.cycle_prior_gate_bias,
                fix_seed)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_ft{}_sl{}_pl{}_cycle{}_cp{}_cph{}_cpk{}_cpg{}_seed{}'.format(
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.pred_len,
            args.cycle,
            args.use_cycle_prior,
            args.cycle_prior_hidden,
            args.cycle_prior_kernel,
            args.cycle_prior_gate_bias,
            fix_seed)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
