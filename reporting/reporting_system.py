"""
Reporting System for Plant Simulation

This module provides comprehensive reporting capabilities for plant simulation results,
including stream tables, mass balances, energy balances, and equipment summaries.
"""

import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from process_blocks.stream import Stream


class SimulationDataCollector:
    """
    Collects and manages data from unit operations for reporting.
    """
    
    def __init__(self):
        self.streams = {}  # Dictionary of streams
        self.units = {}    # Dictionary of unit operations
        self.connections = []  # List of connections between units
        self.mass_balances = {}  # Mass balance data
        self.energy_balances = {}  # Energy balance data
        self.economic_data = {}  # Economic data
        self.simulation_metadata = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'version': '1.0.0'
        }
    
    def register_stream(self, stream_id: str, stream: Stream, location: str = ""):
        """Register a stream in the data collector."""
        self.streams[stream_id] = {
            'stream': stream,
            'location': location,
            'source_unit': None,
            'target_unit': None
        }
    
    def register_unit(self, unit_id: str, unit_data: Dict[str, Any]):
        """Register a unit operation in the data collector."""
        self.units[unit_id] = unit_data
    
    def record_connection(self, from_unit: str, to_unit: str, stream_id: str):
        """Record a connection between units."""
        self.connections.append({
            'from_unit': from_unit,
            'to_unit': to_unit,
            'stream_id': stream_id
        })
        
        # Update stream source and target
        if stream_id in self.streams:
            self.streams[stream_id]['source_unit'] = from_unit
            self.streams[stream_id]['target_unit'] = to_unit
    
    def calculate_mass_balances(self):
        """Calculate mass balances for all units."""
        for unit_id, unit_data in self.units.items():
            # Find input and output streams for this unit
            input_streams = []
            output_streams = []
            
            for conn in self.connections:
                if conn['to_unit'] == unit_id and conn['stream_id'] in self.streams:
                    input_streams.append(self.streams[conn['stream_id']]['stream'])
                elif conn['from_unit'] == unit_id and conn['stream_id'] in self.streams:
                    # FIXED: Changed from output_streams.append(output_streams.append(...)) to just output_streams.append(...)
                    output_streams.append(self.streams[conn['stream_id']]['stream'])
            
            # Calculate mass balance
            total_input = sum(s.mass_flow_kg_s for s in input_streams)
            total_output = sum(s.mass_flow_kg_s for s in output_streams)
            
            # Calculate closure
            if total_input > 0:
                closure = (total_output / total_input * 100)
            else:
                closure = 100.0 if output_streams else 0.0
            
            # Store results
            self.mass_balances[unit_id] = {
                'input_streams': [s.stream_id for s in input_streams],
                'output_streams': [s.stream_id for s in output_streams],
                'total_input_kg_s': total_input,
                'total_output_kg_s': total_output,
                'closure_percent': closure
            }
    
    def calculate_energy_balances(self):
        """Calculate energy balances for all units."""
        for unit_id, unit_data in self.units.items():
            if 'energy_data' in unit_data:
                energy_data = unit_data['energy_data']
                self.energy_balances[unit_id] = energy_data
    
    def get_stream_table_data(self) -> List[Dict[str, Any]]:
        """Get data for stream table in tabular format."""
        stream_data = []
        
        for stream_id, stream_info in self.streams.items():
            stream = stream_info['stream']
            
            # Basic stream properties
            row = {
                'Stream ID': stream_id,
                'Location': stream_info['location'],
                'Mass Flow (kg/s)': stream.mass_flow_kg_s,
                'Mass Flow (kg/hr)': stream.mass_flow_kg_s * 3600,
                'Temperature (K)': stream.temperature_K,
                'Temperature (°C)': stream.temperature_K - 273.15,
                'Pressure (Pa)': stream.pressure_Pa,
                'Phase': stream.phase,
                'Bulk Density (kg/m³)': stream.bulk_density_kg_m3,
                'Particle Size (µm)': getattr(stream, 'particle_size_p80_um', 0.0)  # Use getattr with default value
            }
            
            # Add composition data
            for component, fraction in stream.composition.items():
                row[f'{component} (%)'] = fraction * 100
            
            stream_data.append(row)
        
        return stream_data
    
    def validate_stream(self, stream: Stream) -> List[str]:
        """
        Validate stream parameters.
        
        Args:
            stream: Stream object to validate
            
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        # Check mass flow
        if stream.mass_flow_kg_s <= 0:
            errors.append(f"Mass flow must be positive. Got: {stream.mass_flow_kg_s} kg/s")
        
        # Check temperature
        if stream.temperature_K <= 0:
            errors.append(f"Temperature must be positive (Kelvin). Got: {stream.temperature_K} K")
        elif stream.temperature_K < 273.15:  # Below 0°C
            errors.append(f"Temperature below freezing point. Got: {stream.temperature_K - 273.15:.1f}°C")
        
        # Check pressure
        if stream.pressure_Pa <= 0:
            errors.append(f"Pressure must be positive. Got: {stream.pressure_Pa} Pa")
        elif stream.pressure_Pa < 50000:  # Below 0.5 atm
            errors.append(f"Pressure very low. Got: {stream.pressure_Pa/101325:.2f} atm")
        
        # Check composition
        if not stream.composition:
            errors.append("Composition cannot be empty")
        else:
            total_composition = sum(stream.composition.values())
            if abs(total_composition - 1.0) > 0.01:
                errors.append(f"Composition must sum to 1.0. Got: {total_composition:.4f}")
            
            # Check for negative or >1 values
            for component, fraction in stream.composition.items():
                if fraction < 0:
                    errors.append(f"Component fraction cannot be negative. Got: {component} = {fraction}")
                elif fraction > 1:
                    errors.append(f"Component fraction cannot exceed 1.0. Got: {component} = {fraction}")
        
        # Check bulk density
        if stream.bulk_density_kg_m3 <= 0:
            errors.append(f"Bulk density must be positive. Got: {stream.bulk_density_kg_m3} kg/m³")
        
        # Check particle size (with special handling for water)
        particle_size = getattr(stream, 'particle_size_p80_um', 0.0)
        
        # Skip particle size validation for water streams
        if stream.phase == "liquid" and stream.composition.get('water', 0) > 0.9:
            # This is likely a water stream, so skip particle size validation
            pass
        elif particle_size <= 0:
            errors.append(f"Particle size must be positive. Got: {particle_size} µm")
        
        return errors

    def validate_unit_connection(self, from_unit: str, to_unit: str, stream_id: str) -> List[str]:
        """
        Validate a unit connection.
        
        Args:
            from_unit: Source unit ID
            to_unit: Target unit ID
            stream_id: Stream ID
            
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        # Check if units exist
        if from_unit not in self.units:
            errors.append(f"Source unit not found: {from_unit}")
        
        if to_unit not in self.units:
            errors.append(f"Target unit not found: {to_unit}")
        
        # Check if stream exists
        if stream_id not in self.streams:
            errors.append(f"Stream not found: {stream_id}")
        
        # Check for circular connections
        if from_unit == to_unit:
            errors.append(f"Circular connection detected: {from_unit} -> {to_unit}")
        
        return errors

    def validate_mass_balance(self, tolerance: float = 0.05) -> List[str]:
        """
        Validate mass balance calculations.
        
        Args:
            tolerance: Acceptable mass balance error (fraction)
            
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        for unit_id, balance in self.mass_balances.items():
            # Check for reasonable closure
            if balance['total_input_kg_s'] == 0 and balance['output_streams']:
                # For units with no output, closure is 100% if there are input streams
                closure = 100.0
            elif balance['total_output_kg_s'] == 0 and not balance['output_streams']:
                # For terminal units with no output streams, closure is 100% if there are input streams
                closure = 100.0 if balance['input_streams'] else 0.0
            else:
                # For regular units, calculate closure as usual
                closure = (balance['total_output_kg_s'] / balance['total_input_kg_s'] * 100) if balance['total_input_kg_s'] > 0 else 0.0
            
            # Check for reasonable closure
            if balance['closure_percent'] < (100 - tolerance * 100) or balance['closure_percent'] > (100 + tolerance * 100):
                errors.append(f"Mass balance closure out of range for {unit_id}: {balance['closure_percent']:.2f}%")
            
            # Check for zero flow with connections
            if balance['total_input_kg_s'] == 0 and balance['input_streams']:
                errors.append(f"Zero input flow with input streams for {unit_id}")
            
            if balance['total_output_kg_s'] == 0 and balance['output_streams']:
                errors.append(f"Zero output flow with output streams for {unit_id}")
            
            # Check for zero flow with connections
            if balance['total_input_kg_s'] == 0 and balance['input_streams']:
                errors.append(f"Zero input flow with input streams for {unit_id}")
            
            # Check for circular connections
            for conn in self.connections:
                if conn['from_unit'] == conn['to_unit']:
                    errors.append(f"Circular connection detected: {conn['from_unit']} -> {conn['to_unit']}")
        
        return errors

    def validate_energy_balance(self, tolerance: float = 0.10) -> List[str]:
        """
        Validate energy balance calculations.
        
        Args:
            tolerance: Acceptable energy balance error (fraction)
            
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        for unit_id, energy in self.energy_balances.items():
            # Check for reasonable efficiency
            efficiency = energy.get('efficiency', 0)
            if efficiency < 0 or efficiency > 1:
                errors.append(f"Efficiency out of range for {unit_id}: {efficiency*100:.2f}%")
            
            # Check for energy conservation
            input_energy = energy.get('mechanical_energy_input_kW', 0)
            useful_energy = energy.get('useful_energy_transfer_kW', 0)
            heat_generated = energy.get('heat_generated_kW', 0)
            
            if input_energy > 0:
                energy_balance = (useful_energy + heat_generated) / input_energy
                if abs(energy_balance - 1.0) > tolerance:
                    errors.append(f"Energy balance not conserved for {unit_id}: {energy_balance:.2f}")
        
        return errors


class ReportGenerator:
    """
    Generates reports in various formats from collected simulation data.
    """
    
    def __init__(self, data_collector: SimulationDataCollector):
        self.data = data_collector
    
    def generate_stream_table(self, format_type: str = 'console', output_file: Optional[str] = None) -> Optional[str]:
        """Generate a stream table report."""
        stream_data = self.data.get_stream_table_data()
        df = pd.DataFrame(stream_data)
        
        if format_type == 'console':
            print("\n" + "="*100)
            print("STREAM TABLE")
            print("="*100)
            print(df.to_string(index=False))
            print("="*100)
            return None
        
        elif format_type == 'csv':
            if output_file:
                df.to_csv(output_file, index=False)
                print(f"Stream table saved to {output_file}")
            return df.to_csv(index=False)
        
        elif format_type == 'excel':
            if output_file:
                with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name='Streams', index=False)
                print(f"Stream table saved to {output_file}")
            return df
        
        return df
    
    def generate_mass_balance_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate a mass balance report."""
        print("\n" + "="*100)
        print("MASS BALANCE SUMMARY")
        print("="*100)
        
        # For our simple process, the overall mass balance is just:
        # Input: Corn stover feedstock
        # Output: Target output (which is the same as the conveyor output)
        
        # Find the corn stover stream
        corn_stover_flow = 0
        for stream_id, stream_info in self.data.streams.items():
            if stream_info['location'] == 'Corn Stover Receiving':
                corn_stover_flow = stream_info['stream'].mass_flow_kg_s
                break
        
        # Find the target output stream
        target_flow = 0
        for stream_id, stream_info in self.data.streams.items():
            if stream_id == 'TARGET':
                target_flow = stream_info['stream'].mass_flow_kg_s
                break
        
        print(f"\nOverall Plant Mass Balance:")
        print(f"  Input (Corn Stover): {corn_stover_flow:.4f} kg/s ({corn_stover_flow*3600:.2f} kg/hr)")
        print(f"  Output (Target): {target_flow:.4f} kg/s ({target_flow*3600:.2f} kg/hr)")
        print(f"  Overall Closure: {(target_flow/corn_stover_flow*100) if corn_stover_flow > 0 else 0:.2f}%")
        
        # Still show individual unit balances
        for unit_id, balance in self.data.mass_balances.items():
            print(f"\nUnit: {unit_id}")
            print(f"  Input Streams: {', '.join(balance['input_streams'])}")
            print(f"  Output Streams: {', '.join(balance['output_streams'])}")
            print(f"  Total Input: {balance['total_input_kg_s']:.4f} kg/s ({balance['total_input_kg_s']*3600:.2f} kg/hr)")
            print(f"  Total Output: {balance['total_output_kg_s']:.4f} kg/s ({balance['total_output_kg_s']*3600:.2f} kg/hr)")
            print(f"  Mass Balance Closure: {balance['closure_percent']:.2f}%")
        
        print("="*100)
    
    def generate_energy_balance_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate an energy balance report."""
        print("\n" + "="*100)
        print("ENERGY BALANCE SUMMARY")
        print("="*100)
        
        total_energy_input = 0
        total_useful_energy = 0
        
        for unit_id, energy_data in self.data.energy_balances.items():
            print(f"\nUnit: {unit_id}")
            if 'mechanical_energy_input_kW' in energy_data:
                print(f"  Mechanical Energy Input: {energy_data['mechanical_energy_input_kW']:.2f} kW")
                total_energy_input += energy_data['mechanical_energy_input_kW']
            
            if 'useful_energy_transfer_kW' in energy_data:
                print(f"  Useful Energy Transfer: {energy_data['useful_energy_transfer_kW']:.2f} kW")
                total_useful_energy += energy_data['useful_energy_transfer_kW']
            
            if 'heat_generated_kW' in energy_data:
                print(f"  Heat Generated: {energy_data['heat_generated_kW']:.2f} kW")
            
            if 'efficiency' in energy_data:
                print(f"  Efficiency: {energy_data['efficiency']*100:.2f}%")
        
        print(f"\nOverall Plant Energy Balance:")
        print(f"  Total Energy Input: {total_energy_input:.2f} kW")
        print(f"  Total Useful Energy: {total_useful_energy:.2f} kW")
        print(f"  Overall Efficiency: {(total_useful_energy/total_energy_input*100) if total_energy_input > 0 else 0:.2f}%")
        print("="*100)
    
    def generate_equipment_summary(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate an equipment sizing summary."""
        print("\n" + "="*100)
        print("EQUIPMENT SIZING SUMMARY")
        print("="*100)
        
        for unit_id, unit_data in self.data.units.items():
            print(f"\nUnit: {unit_id}")
            if 'equipment_specs' in unit_data:
                specs = unit_data['equipment_specs']
                for spec_name, spec_value in specs.items():
                    # Special formatting for residence time
                    if spec_name == 'residence_time_s':
                        print(f"  {spec_name}: {spec_value:.2f} seconds ({spec_value/60:.2f} minutes)")
                    elif spec_name == 'residence_time_min':
                        print(f"  {spec_name}: {spec_value:.2f} minutes ({spec_value*60:.2f} seconds)")
                    else:
                        print(f"  {spec_name}: {spec_value}")
            
            if 'performance_metrics' in unit_data:
                metrics = unit_data['performance_metrics']
                print("  Performance Metrics:")
                for metric_name, metric_value in metrics.items():
                    print(f"    {metric_name}: {metric_value}")
        
        print("="*100)
    
    def generate_ascii_flowsheet(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate an enhanced ASCII flowsheet visualization."""
        print("\n" + "="*100)
        print("PROCESS FLOWSHEET")
        print("="*100)
        
        # Create a simple mapping of unit positions
        unit_positions = {}
        max_units_per_row = 4  # Maximum units to display per row
        
        # Arrange units in a logical flow
        sorted_units = []
        
        # Find feedstock units (no inputs)
        feedstock_units = []
        for unit_id, unit_data in self.data.units.items():
            is_feedstock = unit_data.get('is_feedstock', False)
            has_inputs = False
            for conn in self.data.connections:
                if conn['to_unit'] == unit_id:
                    has_inputs = True
                    break
            if is_feedstock or not has_inputs:
                feedstock_units.append(unit_id)
        
        # Start with feedstock units
        sorted_units.extend(feedstock_units)
        
        # Add other units in order of connections
        remaining_units = [uid for uid in self.data.units.keys() if uid not in sorted_units]
        
        # Simple topological sort
        while remaining_units:
            for unit_id in remaining_units[:]:
                # Check if all inputs are in sorted_units
                all_inputs_sorted = True
                for conn in self.data.connections:
                    if conn['to_unit'] == unit_id and conn['from_unit'] not in sorted_units:
                        all_inputs_sorted = False
                        break
                
                if all_inputs_sorted:
                    sorted_units.append(unit_id)
                    remaining_units.remove(unit_id)
                    break
            
            # Prevent infinite loop
            if len(remaining_units) == len([uid for uid in remaining_units if uid in sorted_units]):
                break
        
        # Generate the flowsheet
        flowsheet_lines = []
        
        # Header
        flowsheet_lines.append("┌" + "─" * 98 + "┐")
        flowsheet_lines.append("│" + " " * 38 + "PROCESS FLOWSHEET" + " " * 38 + "│")
        flowsheet_lines.append("│" + " " * 30 + "Corn Stover → D-Allulose Production" + " " * 30 + "│")
        flowsheet_lines.append("└" + "─" * 98 + "┘")
        flowsheet_lines.append("")
        
        # Generate each unit
        for i, unit_id in enumerate(sorted_units):
            unit_data = self.data.units[unit_id]
            unit_type = unit_data.get('unit_type', 'Unknown Unit')
            
            # Get stream information
            input_flow = 0
            output_flow = 0
            input_temp = 0
            output_temp = 0
            wastewater_flow = 0
            
            # Get input flow and temperature
            for conn in self.data.connections:
                if conn['to_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                    stream = self.data.streams[conn['stream_id']]['stream']
                    input_flow = stream.mass_flow_kg_s * 3600
                    input_temp = stream.temperature_K - 273.15
                    break
            
            # Get output flow(s) and temperature
            output_flows = []
            for conn in self.data.connections:
                if conn['from_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                    stream = self.data.streams[conn['stream_id']]['stream']
                    flow_rate = stream.mass_flow_kg_s * 3600
                    output_flows.append({
                        'to_unit': conn['to_unit'],
                        'flow_rate': flow_rate,
                        'temperature': stream.temperature_K - 273.15
                    })
                    output_temp = stream.temperature_K - 273.15
            
            # Separate solids and wastewater flows for washer
            if unit_id == "WSH-01":
                for flow_info in output_flows:
                    if flow_info['to_unit'] == 'TARGET':
                        output_flow = flow_info['flow_rate']
                    elif flow_info['to_unit'] == 'WST-01':
                        wastewater_flow = flow_info['flow_rate']
            else:
                # For other units, use the first output flow
                if output_flows:
                    output_flow = output_flows[0]['flow_rate']
            
            # Get residence time if available
            residence_time = ""
            if 'equipment_specs' in unit_data:
                if 'residence_time_s' in unit_data['equipment_specs']:
                    residence_time = f"Residence: {unit_data['equipment_specs']['residence_time_s']:.1f}s"
                elif 'residence_time_min' in unit_data['equipment_specs']:
                    residence_time = f"Residence: {unit_data['equipment_specs']['residence_time_min']:.1f}min"
            
            # Unit box
            box_width = max(len(unit_id), len(unit_type)) + 4
            box_line = "┌" + "─" * box_width + "┐"
            flowsheet_lines.append(box_line)
            
            # Unit ID
            id_padding = (box_width - len(unit_id)) // 2
            flowsheet_lines.append("│" + " " * id_padding + unit_id + " " * (box_width - len(unit_id) - id_padding) + "│")
            
            # Unit type
            type_padding = (box_width - len(unit_type)) // 2
            flowsheet_lines.append("│" + " " * type_padding + unit_type + " " * (box_width - len(unit_type) - type_padding) + "│")
            
            flowsheet_lines.append("└" + "─" * box_width + "┘")
            
            # Flow information
            flowsheet_lines.append("    │")
            
            # Special handling for different units
            if unit_id == "WSH-01":
                # Washer with two outputs
                flowsheet_lines.append(f"    ▼ {output_flow:.1f} kg/hr (solids)")
                flowsheet_lines.append(f"    {output_temp:.1f}°C, {residence_time}")
                flowsheet_lines.append("")
                flowsheet_lines.append("    ──────────────────────▶")
                flowsheet_lines.append("")
                flowsheet_lines.append("    │")
                flowsheet_lines.append(f"    ▼ {wastewater_flow:.1f} kg/hr (wastewater)")
                flowsheet_lines.append(f"    {output_temp:.1f}°C")
            elif unit_id == "WTR-01":
                # Water input - fix for display issue
                if input_flow > 0:
                    flowsheet_lines.append(f"    ▼ {input_flow:.1f} kg/hr")
                    flowsheet_lines.append(f"    {input_temp:.1f}°C")
                else:
                    # Fallback to stream connections if input_flow is 0
                    for conn in self.data.connections:
                        if conn['from_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                            stream = self.data.streams[conn['stream_id']]['stream']
                            flow_rate = stream.mass_flow_kg_s * 3600
                            flowsheet_lines.append(f"    ▼ {flow_rate:.1f} kg/hr")
                            flowsheet_lines.append(f"    {stream.temperature_K - 273.15:.1f}°C")
                            break
            elif unit_id == "WST-01":
                # Wastewater output - fix for display issue
                if input_flow > 0:
                    flowsheet_lines.append(f"    ▼ {input_flow:.1f} kg/hr")
                    flowsheet_lines.append(f"    {input_temp:.1f}°C")
                else:
                    # Fallback to stream connections if input_flow is 0
                    for conn in self.data.connections:
                        if conn['to_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                            stream = self.data.streams[conn['stream_id']]['stream']
                            flow_rate = stream.mass_flow_kg_s * 3600
                            flowsheet_lines.append(f"    ▼ {flow_rate:.1f} kg/hr")
                            flowsheet_lines.append(f"    {stream.temperature_K - 273.15:.1f}°C")
                            break
            else:
                # Regular unit with single output
                flowsheet_lines.append(f"    ▼ {output_flow:.1f} kg/hr")
                flowsheet_lines.append(f"    {output_temp:.1f}°C, {residence_time}")
            
            # Arrow to next unit (if not last)
            if i < len(sorted_units) - 1:
                flowsheet_lines.append("")
                flowsheet_lines.append("    ──────────────────────▶")
                flowsheet_lines.append("")
        
        # Print the flowsheet
        for line in flowsheet_lines:
            print(line)
        
        # Add stream connections summary
        print("\nStream Connections:")
        print("-" * 50)
        for conn in self.data.connections:
            from_unit = conn['from_unit']
            to_unit = conn['to_unit']
            stream_id = conn['stream_id']
            
            if stream_id in self.data.streams:
                stream = self.data.streams[stream_id]['stream']
                flow_rate = stream.mass_flow_kg_s * 3600
                print(f"  {from_unit} ──▶ {to_unit} ({stream_id}): {flow_rate:.1f} kg/hr")
        
        print("="*100)
    
    def generate_full_report(self, format_type: str = 'console', base_filename: Optional[str] = None):
        """Generate a complete report with all sections."""
        if format_type == 'console':
            self.generate_ascii_flowsheet('console')
            self.generate_validation_report('console')
            self.generate_stream_table('console')
            self.generate_mass_balance_report('console')
            self.generate_energy_balance_report('console')
            self.generate_equipment_summary('console')
            self.generate_detailed_composition_report('console')
            self.generate_component_balance_report('console')
            self.generate_performance_metrics_report('console')
        
        elif format_type == 'csv':
            if base_filename:
                self.generate_stream_table('csv', f"{base_filename}_streams.csv")
                # Mass and energy balances are printed to console for now
                self.generate_ascii_flowsheet('console')
                self.generate_validation_report('console')
                self.generate_mass_balance_report('console')
                self.generate_energy_balance_report('console')
                self.generate_equipment_summary('console')
                self.generate_detailed_composition_report('console')
        
        elif format_type == 'excel':
            if base_filename:
                try:
                    with pd.ExcelWriter(f"{base_filename}_full_report.xlsx", engine='openpyxl') as writer:
                        # 1. Summary Sheet
                        self._create_summary_sheet(writer)
                        
                        # 2. Validation Sheet
                        self._create_validation_sheet(writer)
                        
                        # 3. Streams Sheet
                        self._create_streams_sheet(writer)
                        
                        # 4. Mass Balance Sheet
                        self._create_mass_balance_sheet(writer)
                        
                        # 5. Energy Balance Sheet
                        self._create_energy_balance_sheet(writer)
                        
                        # 6. Equipment Specs Sheet
                        self._create_equipment_specs_sheet(writer)
                        
                        # 7. Performance Metrics Sheet
                        self._create_performance_metrics_sheet(writer)
                        
                        # 8. Component Tracking Sheet
                        self._create_component_tracking_sheet(writer)
                        
                        # 9. Timing Data Sheet
                        self._create_timing_data_sheet(writer)
                    
                    print(f"Full report saved to {base_filename}_full_report.xlsx")
                except PermissionError:
                    print(f"Warning: Permission denied when trying to write to {base_filename}_full_report.xlsx")
                    print("The file might be open in another program. Falling back to CSV format.")
                    # Fall back to CSV format
                    self.generate_full_report('csv', base_filename)
                except ImportError:
                    print("Warning: openpyxl not installed. Cannot generate Excel report.")
                    print("Install with: pip install openpyxl")
                    # Fall back to CSV format
                    self.generate_full_report('csv', base_filename)
    
    def generate_detailed_composition_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate a detailed composition report showing hierarchical components."""
        print("\n" + "="*100)
        print("DETAILED COMPOSITION REPORT")
        print("="*100)
        
        for stream_id, stream_info in self.data.streams.items():
            stream = stream_info['stream']
            print(f"\nStream: {stream_id} ({stream_info['location']})")
            print(f"  Mass Flow: {stream.mass_flow_kg_s*3600:.2f} kg/hr")
            
            # Main components
            print("\n  Main Components:")
            for component, fraction in stream.composition.items():
                if component in ['glucan', 'xylan', 'lignin', 'protein', 'ash', 'acetyl_groups', 'extractives', 'moisture']:
                    mass_flow = fraction * stream.mass_flow_kg_s * 3600
                    print(f"    {component}: {fraction*100:.2f}% ({mass_flow:.2f} kg/hr)")
            
            # If this is a corn stover stream, show detailed composition
            if 'corn_stover' in stream_id.lower() or stream_info['location'] == 'Corn Stover Receiving':
                # Get detailed composition from corn_stover_specs if available
                for unit_id, unit_data in self.data.units.items():
                    if unit_data.get('unit_type') == 'Corn Stover Feed' and 'corn_stover_specs' in unit_data:
                        specs = unit_data['corn_stover_specs']
                        
                        # Ash composition
                        if 'ash_composition' in specs:
                            print("\n  Ash Composition (as % of total ash):")
                            for component, fraction in specs['ash_composition'].items():
                                print(f"    {component}: {fraction*100:.2f}%")
                        
                        # Amino acid profile
                        if 'amino_acid_profile' in specs:
                            print("\n  Amino Acid Profile (as % of total protein):")
                            for component, fraction in specs['amino_acid_profile'].items():
                                print(f"    {component}: {fraction*100:.2f}%")
                        
                        # Degradation products
                        if 'lignin_degradation_products' in specs:
                            print("\n  Lignin Degradation Products (mg/g dry stover):")
                            for component, value in specs['lignin_degradation_products'].items():
                                print(f"    {component}: {value:.1f}")
                        
                        if 'carbohydrate_degradation_products' in specs:
                            print("\n  Carbohydrate Degradation Products (mg/g dry stover):")
                            for component, value in specs['carbohydrate_degradation_products'].items():
                                print(f"    {component}: {value:.1f}")
        
        print("="*100)
    
    def generate_validation_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate a validation report for the simulation."""
        print("\n" + "="*100)
        print("VALIDATION REPORT")
        print("="*100)
        
        # Stream validation
        print("\nStream Validation:")
        print("-" * 50)
        stream_errors = 0
        for stream_id, stream_info in self.data.streams.items():  # Fixed: Changed self.streams to self.data.streams
            stream = stream_info['stream']
            errors = self.data.validate_stream(stream)
            if errors:
                print(f"  {stream_id}: {len(errors)} error(s)")
                for error in errors:
                    print(f"    - {error}")
                stream_errors += 1
            else:
                print(f"  {stream_id}: OK")
        
        if stream_errors == 0:
            print("  All streams validated successfully")
        
        # Connection validation
        print("\nConnection Validation:")
        print("-" * 50)
        connection_errors = 0
        for conn in self.data.connections:
            errors = self.data.validate_unit_connection(conn['from_unit'], conn['to_unit'], conn['stream_id'])
            if errors:
                print(f"  {conn['from_unit']} -> {conn['to_unit']}: {len(errors)} error(s)")
                for error in errors:
                    print(f"    - {error}")
                connection_errors += 1
            else:
                print(f"  {conn['from_unit']} -> {conn['to_unit']}: OK")
        
        if connection_errors == 0:
            print("  All connections validated successfully")
        
        # Mass balance validation
        print("\nMass Balance Validation:")
        print("-" * 50)
        mass_errors = self.data.validate_mass_balance()
        if mass_errors:
            print("  Mass balance errors:")
            for error in mass_errors:
                print(f"    - {error}")
        else:
            print("  All mass balances validated successfully")
        
        # Energy balance validation
        print("\nEnergy Balance Validation:")
        print("-" * 50)
        energy_errors = self.data.validate_energy_balance()
        if energy_errors:
            print("  Energy balance errors:")
            for error in energy_errors:
                print(f"    - {error}")
        else:
            print("  All energy balances validated successfully")
        
        # Summary
        total_errors = stream_errors + connection_errors + len(mass_errors) + len(energy_errors)
        print("\n" + "="*50)
        print(f"VALIDATION SUMMARY: {total_errors} error(s) found")
        if total_errors == 0:
            print("✓ Simulation validated successfully")
        else:
            print("⚠ Simulation has validation issues - review errors above")
        print("="*50)
    
    def _create_summary_sheet(self, writer):
        """Create a summary sheet with key metrics."""
        summary_data = []
        
        # Overall metrics
        total_input = 0
        total_output = 0
        total_energy = 0
        
        # Find corn stover input
        for stream_id, stream_info in self.data.streams.items():
            if stream_info['location'] == 'Corn Stover Receiving':
                total_input = stream_info['stream'].mass_flow_kg_s * 3600
                break
        
        # Find target output
        for stream_id, stream_info in self.data.streams.items():
            if stream_id == 'TARGET':
                total_output = stream_info['stream'].mass_flow_kg_s * 3600
                break
        
        # Calculate total energy
        for unit_id, energy in self.data.energy_balances.items():
            total_energy += energy.get('mechanical_energy_input_kW', 0)
        
        summary_data.append(['Metric', 'Value', 'Unit'])
        summary_data.append(['Total Input', total_input, 'kg/hr'])
        summary_data.append(['Total Output', total_output, 'kg/hr'])
        summary_data.append(['Mass Balance Closure', (total_output/total_input*100) if total_input > 0 else 0, '%'])
        summary_data.append(['Total Energy Input', total_energy, 'kW'])
        summary_data.append(['Number of Units', len(self.data.units), ''])
        summary_data.append(['Number of Streams', len(self.data.streams), ''])
        
        summary_df = pd.DataFrame(summary_data[1:], columns=summary_data[0])
        summary_df.to_excel(writer, sheet_name='Summary', index=False)

    def _create_streams_sheet(self, writer):
        """Create a detailed streams sheet."""
        stream_data = self.data.get_stream_table_data()
        stream_df = pd.DataFrame(stream_data)
        stream_df.to_excel(writer, sheet_name='Streams', index=False)

    def _create_mass_balance_sheet(self, writer):
        """Create a mass balance sheet."""
        mass_data = []
        mass_data.append(['Unit', 'Input Streams', 'Output Streams', 'Total Input (kg/s)', 'Total Output (kg/s)', 'Closure (%)'])
        
        for unit_id, balance in self.data.mass_balances.items():
            mass_data.append([
                unit_id,
                ', '.join(balance['input_streams']) if balance['input_streams'] else 'None',
                ', '.join(balance['output_streams']) if balance['output_streams'] else 'None',
                balance['total_input_kg_s'],
                balance['total_output_kg_s'],
                balance['closure_percent']
            ])
        
        mass_df = pd.DataFrame(mass_data[1:], columns=mass_data[0])
        mass_df.to_excel(writer, sheet_name='Mass Balance', index=False)

    def _create_energy_balance_sheet(self, writer):
        """Create an energy balance sheet."""
        energy_data = []
        energy_data.append(['Unit', 'Energy Input (kW)', 'Useful Energy (kW)', 'Heat Generated (kW)', 'Efficiency (%)'])
        
        for unit_id, energy in self.data.energy_balances.items():
            energy_data.append([
                unit_id,
                energy.get('mechanical_energy_input_kW', 0),
                energy.get('useful_energy_transfer_kW', 0),
                energy.get('heat_generated_kW', 0),
                energy.get('efficiency', 0) * 100
            ])
        
        energy_df = pd.DataFrame(energy_data[1:], columns=energy_data[0])
        energy_df.to_excel(writer, sheet_name='Energy Balance', index=False)

    def _create_equipment_specs_sheet(self, writer):
        """Create an equipment specifications sheet."""
        equip_data = []
        
        for unit_id, unit_data in self.data.units.items():
            if 'equipment_specs' in unit_data:
                row = {'Unit': unit_id}
                row.update(unit_data['equipment_specs'])
                equip_data.append(row)
        
        if equip_data:
            equip_df = pd.DataFrame(equip_data)
            equip_df.to_excel(writer, sheet_name='Equipment Specs', index=False)

    def _create_performance_metrics_sheet(self, writer):
        """Create a performance metrics sheet."""
        performance_metrics = self.calculate_performance_metrics()
        
        metrics_data = []
        
        for unit_id, metrics in performance_metrics.items():
            for metric_name, metric_value in metrics.items():
                metrics_data.append({
                    'Unit': unit_id,
                    'Metric': metric_name,
                    'Value': metric_value
                })
        
        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data)
            metrics_df.to_excel(writer, sheet_name='Performance Metrics', index=False)

    def _create_component_tracking_sheet(self, writer):
        """Create a component tracking sheet with balances."""
        component_balances = self.calculate_component_balances()
        
        # Overall component balance
        overall_data = []
        overall_data.append(['Component', 'Input (kg/hr)', 'Output (kg/hr)', 'Recovery (%)'])
        
        for component, balance in component_balances.items():
            overall_data.append([
                component,
                balance['total_input'],
                balance['total_output'],
                balance['overall_recovery']
            ])
        
        overall_df = pd.DataFrame(overall_data[1:], columns=overall_data[0])
        overall_df.to_excel(writer, sheet_name='Component Balance', index=False)
        
        # Unit-wise component balance
        unit_data = []
        unit_data.append(['Unit', 'Component', 'Input (kg/hr)', 'Output (kg/hr)', 'Recovery (%)', 'Accumulation (kg/hr)'])
        
        for unit_id in self.data.units:
            for component, balance in component_balances.items():
                if unit_id in balance['unit_balances']:
                    unit_balance = balance['unit_balances'][unit_id]
                    unit_data.append([
                        unit_id,
                        component,
                        unit_balance['input'],
                        unit_balance['output'],
                        unit_balance['recovery'],
                        unit_balance['accumulation']
                    ])
        
        unit_df = pd.DataFrame(unit_data[1:], columns=unit_data[0])
        unit_df.to_excel(writer, sheet_name='Unit Component Balance', index=False)

    def _create_timing_data_sheet(self, writer):
        """Create a timing data sheet."""
        timing_data = []
        timing_data.append(['Unit', 'Residence Time (s)', 'Residence Time (min)'])
        
        for unit_id, unit_data in self.data.units.items():
            if 'equipment_specs' in unit_data and 'residence_time_s' in unit_data['equipment_specs']:
                residence_time = unit_data['equipment_specs']['residence_time_s']
                timing_data.append([
                    unit_id,
                    residence_time,
                    residence_time / 60
                ])
            elif 'equipment_specs' in unit_data and 'residence_time_min' in unit_data['equipment_specs']:
                residence_time = unit_data['equipment_specs']['residence_time_min']
                timing_data.append([
                    unit_id,
                    residence_time * 60,
                    residence_time
                ])
        
        if timing_data:
            timing_df = pd.DataFrame(timing_data[1:], columns=timing_data[0])
            timing_df.to_excel(writer, sheet_name='Timing Data', index=False)

    def _create_validation_sheet(self, writer):
        """Create a validation sheet with all validation errors."""
        validation_data = []
        validation_data.append(['Type', 'ID', 'Error Message'])
        
        # Stream validation errors
        for stream_id, stream_info in self.data.streams.items():
            errors = stream_info.get('validation_errors', [])
            for error in errors:
                validation_data.append(['Stream', stream_id, error])
        
        # Connection validation errors
        for conn in self.data.connections:
            errors = conn.get('validation_errors', [])
            for error in errors:
                validation_data.append(['Connection', f"{conn['from_unit']} -> {conn['to_unit']}", error])
        
        # Mass balance validation errors
        mass_errors = self.data.validate_mass_balance()
        for error in mass_errors:
            validation_data.append(['Mass Balance', 'Overall', error])
        
        # Energy balance validation errors
        energy_errors = self.data.validate_energy_balance()
        for error in energy_errors:
            validation_data.append(['Energy Balance', 'Overall', error])
        
        if len(validation_data) > 1:  # More than just the header
            validation_df = pd.DataFrame(validation_data[1:], columns=validation_data[0])
            validation_df.to_excel(writer, sheet_name='Validation', index=False)

    def get_all_components(self):
        """Get a list of all components in the simulation."""
        components = set()
        for stream_id, stream_info in self.data.streams.items():
            stream = stream_info['stream']
            components.update(stream.composition.keys())
        return sorted(list(components))

    def calculate_component_balances(self):
        """
        Calculate component balances for all units.
        """
        component_balances = {}
        
        for component in self.get_all_components():
            component_balances[component] = {
                'total_input': 0,
                'total_output': 0,
                'unit_balances': {}
            }
            
            # Calculate for each unit
            for unit_id in self.data.units:
                input_mass = self.calculate_component_input(unit_id, component)
                output_mass = self.calculate_component_output(unit_id, component)
                
                component_balances[component]['unit_balances'][unit_id] = {
                    'input': input_mass,
                    'output': output_mass,
                    'recovery': (output_mass / input_mass * 100) if input_mass > 0 else 0,
                    'accumulation': output_mass - input_mass
                }
                
                # For overall balance, sum all inputs and outputs
                component_balances[component]['total_input'] += input_mass
                component_balances[component]['total_output'] += output_mass
            
            # Calculate overall recovery
            if component_balances[component]['total_input'] > 0:
                component_balances[component]['overall_recovery'] = (
                    component_balances[component]['total_output'] / 
                    component_balances[component]['total_input'] * 100
                )
            else:
                component_balances[component]['overall_recovery'] = 0
        
        return component_balances

    def calculate_component_input(self, unit_id, component):
        """Calculate the input mass flow of a component to a unit."""
        input_mass = 0
        
        for conn in self.data.connections:
            if conn['to_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                stream = self.data.streams[conn['stream_id']]['stream']
                if component in stream.composition:
                    input_mass += stream.composition[component] * stream.mass_flow_kg_s * 3600
        
        return input_mass

    def calculate_component_output(self, unit_id, component):
        """Calculate the output mass flow of a component from a unit."""
        output_mass = 0
        
        for conn in self.data.connections:
            if conn['from_unit'] == unit_id and conn['stream_id'] in self.data.streams:
                stream = self.data.streams[conn['stream_id']]['stream']
                if component in stream.composition:
                    output_mass += stream.composition[component] * stream.mass_flow_kg_s * 3600
        
        return output_mass

    def generate_component_balance_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate a component balance report."""
        print("\n" + "="*100)
        print("COMPONENT BALANCE REPORT")
        print("="*100)
        print("Note: Recovery >100% is normal when water is added to the system")
        print("="*100)
        
        component_balances = self.calculate_component_balances()
        
        if not component_balances:
            print("No component data available")
            return
        
        # Overall component balance
        print("\nOverall Component Balance:")
        print("-" * 50)
        print(f"{'Component':<15} {'Input (kg/hr)':<15} {'Output (kg/hr)':<15} {'Recovery (%)':<15}")
        print("-" * 50)
        
        for component, balance in component_balances.items():
            print(f"{component:<15} {balance['total_input']:<15.2f} {balance['total_output']:<15.2f} {balance['overall_recovery']:<15.2f}")
        
        # Add a note about water addition
        print("\nNote: Water addition increases total output mass, causing recovery >100%")
        print("      for components that are present in the added water.")
        
        # Unit-wise component balance
        print("\nUnit-wise Component Balance:")
        print("=" * 100)
        
        for unit_id in self.data.units:
            print(f"\nUnit: {unit_id}")
            print("-" * 50)
            print(f"{'Component':<15} {'Input (kg/hr)':<15} {'Output (kg/hr)':<15} {'Recovery (%)':<15} {'Accumulation (kg/hr)':<18}")
            print("-" * 50)
            
            has_data = False
            for component, balance in component_balances.items():
                if unit_id in balance['unit_balances']:
                    unit_balance = balance['unit_balances'][unit_id]
                    print(f"{component:<15} {unit_balance['input']:<15.2f} {unit_balance['output']:<15.2f} "
                        f"{unit_balance['recovery']:<15.2f} {unit_balance['accumulation']:<18.2f}")
                    has_data = True
            
            if not has_data:
                print("  No component data available for this unit")
        
        print("="*100)

    def calculate_performance_metrics(self):
        """Calculate detailed performance metrics for all units."""
        performance_metrics = {}
        
        for unit_id, unit_data in self.data.units.items():
            metrics = {}
            
            if unit_data.get('unit_type') == 'Belt Conveyor':
                specs = unit_data['equipment_specs']
                
                # Capacity utilization
                actual_capacity = specs.get('capacity_kg_s', 0) * 3600  # kg/hr
                design_capacity = self.calculate_design_capacity(specs)
                
                # Only calculate utilization if design_capacity > 0
                if design_capacity > 0:
                    metrics['capacity_utilization_percent'] = (actual_capacity / design_capacity) * 100
                else:
                    metrics['capacity_utilization_percent'] = 0
                
                # Specific energy consumption (with error handling)
                actual_motor_power_kW = specs.get('actual_motor_power_kW', 0)
                if actual_capacity > 0:
                    metrics['specific_energy_kW_per_ton'] = actual_motor_power_kW / (actual_capacity / 1000)
                else:
                    metrics['specific_energy_kW_per_ton'] = 0
                
                # Throughput efficiency
                metrics['throughput_efficiency'] = self.calculate_throughput_efficiency(specs)
                
                # Residence time
                if 'residence_time_s' in specs:
                    metrics['residence_time_s'] = specs['residence_time_s']
                    metrics['residence_time_min'] = specs['residence_time_s'] / 60
                
                # Power efficiency
                power_at_pulley_kW = specs.get('power_at_pulley_kW', 0)
                if actual_motor_power_kW > 0:
                    metrics['power_efficiency_percent'] = (power_at_pulley_kW / actual_motor_power_kW) * 100
                else:
                    metrics['power_efficiency_percent'] = 0
            
            elif unit_data.get('unit_type') == 'Rotary Drum Washer':
                specs = unit_data['equipment_specs']
                
                # Residence time
                if 'residence_time_min' in specs:
                    metrics['residence_time_min'] = specs['residence_time_min']
                    metrics['residence_time_s'] = specs['residence_time_min'] * 60
                
                # Motor power
                if 'motor_power_kW' in specs:
                    metrics['motor_power_kW'] = specs['motor_power_kW']
                
                # Water usage
                if 'water_to_solids_ratio' in specs:
                    metrics['water_to_solids_ratio'] = specs['water_to_solids_ratio']
                
                # Washing efficiency
                if 'performance_metrics' in unit_data:
                    perf_metrics = unit_data['performance_metrics']
                    if 'washing_efficiency_ash' in perf_metrics:
                        metrics['washing_efficiency_ash_percent'] = perf_metrics['washing_efficiency_ash'] * 100
                    if 'washing_efficiency_k' in perf_metrics:
                        metrics['washing_efficiency_k_percent'] = perf_metrics['washing_efficiency_k'] * 100
                    if 'washing_efficiency_cl' in perf_metrics:
                        metrics['washing_efficiency_cl_percent'] = perf_metrics['washing_efficiency_cl'] * 100
            
            performance_metrics[unit_id] = metrics
        
        return performance_metrics

    def calculate_design_capacity(self, specs):
        """Calculate the design capacity of a belt conveyor."""
        # Get parameters with defaults
        belt_width_m = specs.get('belt_width_m', 0.6)
        belt_speed_m_s = specs.get('belt_speed_m_s', 2.0)
        bulk_density_kg_m3 = 60.0  # Default for corn stover
        
        # Validate parameters
        if belt_width_m <= 0 or belt_speed_m_s <= 0:
            return 0
        
        # Approximate cross-sectional area
        area_m2 = 0.05 * belt_width_m  # Simplified calculation
        
        # Capacity in kg/s
        capacity_kg_s = area_m2 * belt_speed_m_s * bulk_density_kg_m3
        
        return capacity_kg_s * 3600  # Convert to kg/hr

    def calculate_throughput_efficiency(self, specs):
        """Calculate throughput efficiency for a belt conveyor."""
        # Get parameters with defaults
        belt_speed_m_s = specs.get('belt_speed_m_s', 2.0)
        belt_width_m = specs.get('belt_width_m', 0.6)
        
        # Validate parameters
        if belt_speed_m_s <= 0 or belt_width_m <= 0:
            return 0
        
        # Optimal speed for efficiency (simplified)
        optimal_speed = 1.5  # m/s
        
        # Efficiency based on speed
        speed_efficiency = 1.0 - abs(belt_speed_m_s - optimal_speed) / optimal_speed * 0.3
        speed_efficiency = max(0, speed_efficiency)  # Ensure non-negative
        
        # Efficiency based on loading (simplified)
        loading_efficiency = 0.9  # Assume 90% loading
        
        return speed_efficiency * loading_efficiency * 100

    def generate_performance_metrics_report(self, format_type: str = 'console', output_file: Optional[str] = None):
        """Generate a performance metrics report."""
        print("\n" + "="*100)
        print("PERFORMANCE METRICS REPORT")
        print("="*100)
        
        performance_metrics = self.calculate_performance_metrics()
        
        for unit_id, metrics in performance_metrics.items():
            print(f"\nUnit: {unit_id}")
            print("-" * 50)
            
            if not metrics:
                print("  No performance metrics available")
                continue
            
            for metric_name, metric_value in metrics.items():
                # Format based on metric type
                if 'percent' in metric_name:
                    print(f"  {metric_name}: {metric_value:.2f}%")
                elif 'time' in metric_name:
                    if 's' in metric_name:
                        print(f"  {metric_name}: {metric_value:.2f} seconds")
                    else:
                        print(f"  {metric_name}: {metric_value:.2f} minutes")
                else:
                    print(f"  {metric_name}: {metric_value:.2f}")
        
        print("="*100)