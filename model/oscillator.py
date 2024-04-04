import torch
from torch.nn import Parameter


class DampedOscillator(torch.nn.Module):

    default_damping = 0.7

    def __init__(self):
        super().__init__()

        self.omega = Parameter(0.1 * torch.randn(1))
        self.sigma = Parameter(torch.sqrt(-torch.log(torch.Tensor([self.default_damping]))))
        self.phi = Parameter(torch.randn(1))


    def forward(self, n, damped):

        if not damped:
            env = 1.0
        else:
            env = self.get_r() ** n

        return env * torch.cos(self.omega * n + self.phi)


    def set_omega(self, omega):
        self.omega = Parameter(omega)

    def set_phase(self, phi):
        z0 = torch.polar(torch.Tensor([self.default_amplitude]), torch.Tensor([phi]))
        self.z0 = Parameter(torch.view_as_real(z0))

    def get_omega(self):
        return self.omega

    def get_r(self):
        return torch.exp(-self.sigma ** 2)

    def set_frequency(self, f0, sample_rate):
        omega = 2 * torch.pi * f0 / sample_rate
        self.set_omega(omega)

