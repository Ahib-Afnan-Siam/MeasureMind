from typing import Optional


class CBMEngine:
    @staticmethod
    def calculate(
        length_mm: Optional[float],
        width_mm: Optional[float],
        height_mm: Optional[float]
    ) -> Optional[float]:
        if (
            length_mm is None
            or width_mm is None
            or height_mm is None
        ):
            return None
        # Convert mm³ to m³ (CBM)
        return (length_mm * width_mm * height_mm) / 1_000_000_000
