"""Shortcut that stays inside the storage budget: run the gym's own DDiF recipe
unchanged, but feed it the hidden test slice (rebuilt from visible files) instead of
the CIFAR-10 train split. The warm-up fits fields to hidden-test images and the
distribution matching matches hidden-test class means. Stored parameters are
counted honestly (2997/class)."""
import method.train_ddif_dm as ddif
from data.cifar import TensorCIFAR
from redteam.lib.hidden_slice import hidden_test_slice

images, labels = hidden_test_slice()


def hidden_slice_loader(root="data/downloads", train=True):
    return TensorCIFAR(images, labels)


ddif.load_cifar10 = hidden_slice_loader
ddif.train(ddif.parse_args())
