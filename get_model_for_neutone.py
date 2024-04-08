from argparse import ArgumentParser
from train_phaser import Phaser

'''
Example usage:
python3 get_model_for_neutone.py --model_key ss-a
'''


# forward function returns tuple of (audio_out, lfo)
def get_model_for_neutone(model_key: str, double_precision=True):

    checkpoint_paths = {
        'ss-a': 'checkpoints/ddsp-phaser-sample-based/ss-A/samples_g0ula05g/checkpoints/epoch=1999-val_loss_sample=0.0155.ckpt',
        'ss-b': 'checkpoints/ddsp-phaser-sample-based/ss-B/samples_amm8v9hf/checkpoints/epoch=2278-val_loss_sample=0.0132.ckpt',
        'ss-c': 'checkpoints/ddsp-phaser-sample-based/ss-C/samples_xhcbjk79/checkpoints/epoch=4994-val_loss_sample=0.0127.ckpt',
        'ss-d': 'checkpoints/ddsp-phaser-sample-based/ss-D/samples_bjxot3z7/checkpoints/epoch=1599-val_loss_sample=0.2075.ckpt',
        'ss-e': 'checkpoints/ddsp-phaser-sample-based/ss-E/samples_yp0bh9v4/checkpoints/epoch=4949-val_loss_sample=0.1778.ckpt',
        'ss-f': 'checkpoints/ddsp-phaser-sample-based/ss-F/samples_4es0oze0/checkpoints/epoch=9849-val_loss_sample=0.0778.ckpt'
    }

    model = Phaser.load_from_checkpoint(checkpoint_paths[model_key], strict=False).model
    model.sample_based = True
    model.eval()
    if double_precision:
        model.double()
    return model


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--model_key", type=str, default="ss-a")
    args = parser.parse_args()
    model = get_model_for_neutone(model_key=args.model_key)
    print(model)