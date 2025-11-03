"""
Centralized process state manager for bioprocess simulation.
Enables automatic data propagation, component tracking, and mass balance auditing.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from .stream import Stream  # Assumes Stream is in the same package


@dataclass
class ProcessState:
    """
    Global repository for all process data during simulation.
    
    Attributes:
        streams: Dict mapping stream_id → Stream object
        equipment_results: Dict mapping equipment_id → simulation results dict
        transformations: List of transformation records for auditability
        ion_compositions: Dict mapping stream_id → ion composition dict
    """
    streams: Dict[str, Stream] = field(default_factory=dict)
    equipment_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    transformations: List[Dict[str, Any]] = field(default_factory=list)
    ion_compositions: Dict[str, Dict[str, float]] = field(default_factory=dict)  # NEW!

    def add_stream(self, stream_id: str, stream: Stream) -> None:
        """Register a stream in the global state."""
        if not isinstance(stream, Stream):
            raise TypeError(f"Expected Stream object, got {type(stream)}")
        self.streams[stream_id] = stream

    def get_stream(self, stream_id: str) -> Stream:
        """Retrieve a stream by ID with clear error messaging."""
        if stream_id not in self.streams:
            available = list(self.streams.keys())
            raise KeyError(
                f"Stream '{stream_id}' not found in PROCESS_STATE. "
                f"Available streams: {available}"
            )
        return self.streams[stream_id]

    def add_equipment_result(self, equipment_id: str, result: Dict[str, Any]) -> None:
        """Store equipment simulation results (e.g., pump power, reactor conversion)."""
        if not isinstance(result, dict):
            raise TypeError("Equipment result must be a dictionary")
        self.equipment_results[equipment_id] = result

    def get_equipment_result(self, equipment_id: str) -> Dict[str, Any]:
        """Retrieve equipment results by ID."""
        if equipment_id not in self.equipment_results:
            available = list(self.equipment_results.keys())
            raise KeyError(
                f"Equipment result '{equipment_id}' not found. "
                f"Available: {available}"
            )
        return self.equipment_results[equipment_id]

    def add_ion_composition(self, stream_id: str, ion_dict: Dict[str, float]) -> None:
        """Add ion composition for a stream."""
        if not isinstance(ion_dict, dict):
            raise TypeError("Ion composition must be a dictionary")
        self.ion_compositions[stream_id] = ion_dict

    def get_ion_composition(self, stream_id: str) -> Dict[str, float]:
        """Get ion composition for a stream."""
        if stream_id not in self.ion_compositions:
            available = list(self.ion_compositions.keys())
            # Return empty dict instead of error, so cells don't break if no ions defined
            return {}
        return self.ion_compositions[stream_id]

    def log_transformation(
        self,
        from_stream: str,
        to_stream: str,
        unit_op: str,
        consumed: Dict[str, float],
        produced: Dict[str, float],
        notes: Optional[str] = None
    ) -> None:
        """
        Log a component transformation for mass balance auditing.
        
        Example:
            log_transformation(
                from_stream="hydrolysate_in",
                to_stream="hydrolysate_out",
                unit_op="acid_hydrolysis",
                consumed={"glucan": 0.35},
                produced={"glucose": 0.32, "cellobiose": 0.03}
            )
        """
        record = {
            "from_stream": from_stream,
            "to_stream": to_stream,
            "unit_op": unit_op,
            "consumed": consumed,
            "produced": produced,
            "notes": notes
        }
        self.transformations.append(record)


# Singleton instance – the single source of truth for the entire simulation
PROCESS_STATE = ProcessState()