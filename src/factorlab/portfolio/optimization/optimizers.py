"""
Updated V2 PortfolioOptimizer factory for:
    src/factorlab/portfolio/optimization/optimizers.py

Registers HRP, HERC, NCO, and CVaROptimizer alongside the existing V2 optimizers.
"""

from typing import Dict, List, Type

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.portfolio.optimization.black_litterman import BlackLittermanOptimizer
from factorlab.portfolio.optimization.constrained_mvo import ConstrainedMeanVarianceOptimizer
from factorlab.portfolio.optimization.garleanu_pedersen import GarleanuPedersenOptimizer
from factorlab.portfolio.optimization.cdar import CDaROptimizer
from factorlab.portfolio.optimization.cvar import CVaROptimizer
from factorlab.portfolio.optimization.epo import EnhancedPortfolioOptimizer
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.herc import HERC
from factorlab.portfolio.optimization.hrp import HRP
from factorlab.portfolio.optimization.inverse_variance import InverseVariance
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.portfolio.optimization.max_diversification import MaxDiversification
from factorlab.portfolio.optimization.min_vol import MinVolOptimizer
from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer
from factorlab.portfolio.optimization.nco import NCO
from factorlab.portfolio.optimization.risk_parity import RiskParity
from factorlab.portfolio.optimization.signal_weighted import SignalWeighted


class PortfolioOptimizer:
    """Factory class centralizing creation and discovery of all PortfolioOptimizerBase implementations."""

    _OPTIMIZER_MAP: Dict[str, Type[PortfolioOptimizerBase]] = {
        "equal_weighted": EqualWeighted,
        "inverse_volatility": InverseVolatility,
        "inverse_variance": InverseVariance,
        "signal_weighted": SignalWeighted,
        "min_vol": MinVolOptimizer,
        "risk_parity": RiskParity,
        "max_diversification": MaxDiversification,
        "mean_variance": MeanVarianceOptimizer,
        "constrained_mean_variance": ConstrainedMeanVarianceOptimizer,
        "epo": EnhancedPortfolioOptimizer,
        "garleanu_pedersen": GarleanuPedersenOptimizer,
        "black_litterman": BlackLittermanOptimizer,
        "hrp": HRP,
        "herc": HERC,
        "nco": NCO,
        "cvar": CVaROptimizer,
        "cdar": CDaROptimizer,
    }

    @classmethod
    def available_methods(cls) -> List[str]:
        return list(cls._OPTIMIZER_MAP.keys())

    @classmethod
    def get_optimizer_metadata(cls) -> Dict[str, str]:
        metadata: Dict[str, str] = {}
        for alias, opt_cls in cls._OPTIMIZER_MAP.items():
            try:
                metadata[alias] = opt_cls().description
            except Exception as exc:
                metadata[alias] = f"Unavailable ({exc})"
        return metadata

    @classmethod
    def create_optimizer(cls, method: str, **kwargs) -> PortfolioOptimizerBase:
        if method not in cls._OPTIMIZER_MAP:
            raise ValueError(
                f"Invalid optimizer method '{method}'. Must be one of {list(cls._OPTIMIZER_MAP.keys())}"
            )
        return cls._OPTIMIZER_MAP[method](**kwargs)
