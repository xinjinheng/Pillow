# Physical Lighting Model for Image Rendering
# This module provides support for realistic physical lighting simulation and adjustment

from __future__ import annotations

import numpy as np
from typing import Dict, Any, Tuple, Optional, Sequence
from dataclasses import dataclass
from . import Image


@dataclass
class LightSource:
    """
    Represents a light source with physical properties
    """
    position: Tuple[float, float, float]  # (x, y, z) in image coordinates
    intensity: float  # 0-1
    color: Tuple[float, float, float]  # RGB 0-1
    type: str  # "point", "directional", "ambient"
    radius: float = 0.0  # For point lights
    direction: Tuple[float, float, float] = (0.0, 0.0, 1.0)  # For directional lights


@dataclass
class MaterialProperties:
    """
    Represents material properties for PBR rendering
    """
    diffuse: Tuple[float, float, float]  # Diffuse reflectivity (RGB)
    specular: Tuple[float, float, float]  # Specular reflectivity (RGB)
    roughness: float  # 0-1 (0 = smooth, 1 = rough)
    metalness: float  # 0-1 (0 = dielectric, 1 = metal)
    ambient_occlusion: float  # 0-1


class LightAnalyzer:
    """
    Analyzes lighting information from an image
    """
    
    def __init__(self):
        """Initialize the light analyzer"""
        pass
    
    def analyze(self, image: Image.Image) -> Dict[str, Any]:
        """
        Analyze lighting information from an image
        
        :param image: Input image
        :return: Lighting analysis results
        """
        # Extract EXIF metadata
        exif_data = image._getexif() if hasattr(image, '_getexif') else None
        
        # Analyze histogram to find bright areas (potential light sources)
        img_array = np.array(image)
        
        # Convert to grayscale for brightness analysis
        if len(img_array.shape) == 3:
            gray = np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140])
        else:
            gray = img_array
        
        # Find brightest regions
        bright_pixels = np.where(gray > gray.max() * 0.8)
        
        # Estimate light source position (simplified)
        if len(bright_pixels[0]) > 0:
            avg_y = np.mean(bright_pixels[0])
            avg_x = np.mean(bright_pixels[1])
            light_position = (avg_x, avg_y, 100.0)  # Assume light is above the image
        else:
            light_position = (image.width / 2, image.height / 2, 100.0)
        
        # Estimate main light direction (simplified)
        light_direction = (0.0, 0.0, 1.0)  # Default to downward direction
        
        # Estimate ambient light (average brightness)
        ambient_intensity = np.mean(gray) / 255.0
        
        return {
            'exif': exif_data,
            'main_light': {
                'position': light_position,
                'intensity': 0.8,
                'color': (1.0, 1.0, 1.0),
                'type': 'point'
            },
            'ambient_light': {
                'intensity': ambient_intensity,
                'color': (1.0, 1.0, 1.0)
            },
            'light_direction': light_direction
        }


class PBRRenderer:
    """
    Physically-Based Renderer (PBR) for image lighting
    """
    
    def __init__(self):
        """Initialize the PBR renderer"""
        pass
    
    def render(self, image: Image.Image, light_sources: Sequence[LightSource], material: MaterialProperties) -> Image.Image:
        """
        Render the image with the given lighting and material properties
        
        :param image: Input image
        :param light_sources: List of light sources
        :param material: Material properties
        :return: Rendered image
        """
        img_array = np.array(image, dtype=np.float32) / 255.0
        height, width, channels = img_array.shape
        
        # Initialize rendered image
        rendered = np.zeros_like(img_array)
        
        # Calculate surface normals (simplified - assume flat surface)
        normals = np.ones((height, width, 3), dtype=np.float32)
        normals[..., 2] = 1.0  # Pointing outward from the image plane
        
        # Calculate view direction (assume camera at (width/2, height/2, -100))
        camera_pos = np.array([width / 2, height / 2, -100.0])
        
        for y in range(height):
            for x in range(width):
                # Surface position
                pos = np.array([x, y, 0.0])
                
                # View direction
                view_dir = camera_pos - pos
                view_dir = view_dir / np.linalg.norm(view_dir)
                
                # Initialize lighting components
                diffuse_total = np.zeros(3)
                specular_total = np.zeros(3)
                ambient_total = np.zeros(3)
                
                for light in light_sources:
                    if light.type == 'ambient':
                        # Ambient light
                        ambient = np.array(light.color) * light.intensity
                        ambient_total += ambient
                    else:
                        # Point or directional light
                        if light.type == 'point':
                            # Light direction from surface to light
                            light_dir = np.array(light.position) - pos
                            distance = np.linalg.norm(light_dir)
                            light_dir = light_dir / distance
                            
                            # Attenuation (inverse square law)
                            attenuation = 1.0 / (1.0 + 0.01 * distance + 0.001 * distance ** 2)
                        else:  # directional
                            light_dir = np.array(light.direction)
                            light_dir = light_dir / np.linalg.norm(light_dir)
                            attenuation = 1.0
                        
                        # Diffuse component (Lambertian)
                        n_dot_l = max(np.dot(normals[y, x], light_dir), 0.0)
                        diffuse = np.array(light.color) * light.intensity * n_dot_l
                        diffuse_total += diffuse * attenuation
                        
                        # Specular component (Blinn-Phong approximation)
                        half_dir = (light_dir + view_dir) / np.linalg.norm(light_dir + view_dir)
                        n_dot_h = max(np.dot(normals[y, x], half_dir), 0.0)
                        
                        # Calculate specular power based on roughness
                        # Roughness to specular power conversion: power = 2 / (roughness^4) - 2
                        roughness = max(material.roughness, 0.01)
                        spec_power = 2.0 / (roughness ** 4) - 2.0
                        
                        specular = np.array(light.color) * light.intensity * (n_dot_h ** spec_power)
                        specular_total += specular * attenuation
                
                # Combine lighting components
                # Base color from image
                base_color = img_array[y, x, :3]  # Ignore alpha if present
                
                # Apply material properties
                # For metals, specular color is tinted by base color
                if material.metalness > 0.0:
                    spec_color = base_color * material.metalness + np.array(material.specular) * (1.0 - material.metalness)
                else:
                    spec_color = np.array(material.specular)
                
                # Diffuse color is base color for dielectrics, or black for metals
                diffuse_color = base_color * (1.0 - material.metalness)
                
                # Ambient occlusion
                ao = material.ambient_occlusion
                
                # Final color calculation
                final_color = (
                    ambient_total * diffuse_color +
                    diffuse_total * diffuse_color +
                    specular_total * spec_color
                ) * ao
                
                # Clip to 0-1 range
                final_color = np.clip(final_color, 0.0, 1.0)
                
                # Preserve alpha channel if present
                if channels == 4:
                    rendered[y, x, :3] = final_color
                    rendered[y, x, 3] = img_array[y, x, 3]
                else:
                    rendered[y, x] = final_color
        
        # Convert back to 8-bit image
        rendered_8bit = (rendered * 255).astype(np.uint8)
        return Image.fromarray(rendered_8bit, mode=image.mode)
    
    def adjust_lighting(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """
        Adjust lighting parameters of an image
        
        :param image: Input image
        :param params: Lighting adjustment parameters
        :return: Adjusted image
        """
        # Extract parameters
        brightness = params.get('brightness', 0.0)
        contrast = params.get('contrast', 0.0)
        exposure = params.get('exposure', 0.0)
        ambient = params.get('ambient', 0.0)
        
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        # Apply exposure adjustment
        img_array = img_array * (2.0 ** exposure)
        
        # Apply brightness adjustment
        img_array += brightness
        
        # Apply contrast adjustment
        if contrast != 0:
            factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
            img_array = factor * (img_array - 0.5) + 0.5
        
        # Apply ambient light adjustment
        img_array += ambient * 0.1
        
        # Clip and convert back to 8-bit
        img_array = np.clip(img_array, 0.0, 1.0)
        img_8bit = (img_array * 255).astype(np.uint8)
        
        return Image.fromarray(img_8bit, mode=image.mode)
    
    def change_material(self, image: Image.Image, material: MaterialProperties) -> Image.Image:
        """
        Change the material properties of an image
        
        :param image: Input image
        :param material: New material properties
        :return: Image with new material applied
        """
        # Simplified material change - adjust based on material properties
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        # Adjust based on roughness (add noise for rough surfaces)
        if material.roughness > 0.3:
            noise = np.random.normal(0, material.roughness * 0.1, img_array.shape)
            img_array += noise
        
        # Adjust based on metalness (increase contrast for metals)
        if material.metalness > 0.5:
            img_array = img_array * (1.0 + material.metalness * 0.5)
        
        # Adjust based on ambient occlusion
        img_array *= material.ambient_occlusion
        
        # Clip and convert back to 8-bit
        img_array = np.clip(img_array, 0.0, 1.0)
        img_8bit = (img_array * 255).astype(np.uint8)
        
        return Image.fromarray(img_8bit, mode=image.mode)


class LightingManager:
    """
    Manages lighting settings and rendering
    """
    
    def __init__(self):
        """Initialize the lighting manager"""
        self.analyzer = LightAnalyzer()
        self.renderer = PBRRenderer()
        self.light_sources: List[LightSource] = []
        self.material = MaterialProperties(
            diffuse=(0.8, 0.8, 0.8),
            specular=(0.2, 0.2, 0.2),
            roughness=0.5,
            metalness=0.0,
            ambient_occlusion=1.0
        )
    
    def analyze_image_lighting(self, image: Image.Image) -> Dict[str, Any]:
        """
        Analyze lighting from an image
        
        :param image: Input image
        :return: Lighting analysis results
        """
        return self.analyzer.analyze(image)
    
    def set_light_sources(self, light_sources: Sequence[LightSource]):
        """
        Set the light sources to use for rendering
        
        :param light_sources: List of light sources
        """
        self.light_sources = list(light_sources)
    
    def set_material(self, material: MaterialProperties):
        """
        Set the material properties to use for rendering
        
        :param material: Material properties
        """
        self.material = material
    
    def render_image(self, image: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Render the image with current lighting and material settings
        
        :param image: Input image
        :return: Tuple of (rendered_image, render_info)
        """
        if not self.light_sources:
            # If no light sources set, analyze from image
            analysis = self.analyzer.analyze(image)
            main_light = analysis['main_light']
            ambient_light = analysis['ambient_light']
            
            self.light_sources = [
                LightSource(**main_light),
                LightSource(
                    position=(0, 0, 0),
                    intensity=ambient_light['intensity'],
                    color=ambient_light['color'],
                    type='ambient'
                )
            ]
        
        rendered = self.renderer.render(image, self.light_sources, self.material)
        
        # Calculate rendering statistics
        original_hist = self._calculate_histogram(image)
        rendered_hist = self._calculate_histogram(rendered)
        
        render_info = {
            'light_sources': len(self.light_sources),
            'material': asdict(self.material),
            'histogram_diff': self._compare_histograms(original_hist, rendered_hist),
            'brightness_change': np.mean(np.array(rendered)) - np.mean(np.array(image))
        }
        
        return rendered, render_info
    
    def _calculate_histogram(self, image: Image.Image) -> Dict[str, np.ndarray]:
        """Calculate histogram for an image"""
        img_array = np.array(image)
        hist = {}
        
        if len(img_array.shape) == 3:
            # Color image
            for i, channel in enumerate(['R', 'G', 'B']):
                hist[channel] = np.histogram(img_array[..., i], bins=256, range=(0, 255))[0]
        else:
            # Grayscale image
            hist['L'] = np.histogram(img_array, bins=256, range=(0, 255))[0]
        
        return hist
    
    def _compare_histograms(self, hist1: Dict[str, np.ndarray], hist2: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Compare two histograms"""
        diff = {}
        for channel in hist1:
            if channel in hist2:
                # Chi-squared distance
                h1 = hist1[channel].astype(np.float32)
                h2 = hist2[channel].astype(np.float32)
                sum_h1_h2 = h1 + h2
                sum_h1_h2[sum_h1_h2 == 0] = 1  # Avoid division by zero
                chi2 = np.sum(((h1 - h2) ** 2) / sum_h1_h2)
                diff[channel] = chi2
        
        return diff
    
    def save_lighting_config(self, filename: str):
        """
        Save lighting configuration to a file
        
        :param filename: Path to save the configuration
        """
        config = {
            'light_sources': [asdict(light) for light in self.light_sources],
            'material': asdict(self.material)
        }
        
        with open(filename, 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_lighting_config(self, filename: str):
        """
        Load lighting configuration from a file
        
        :param filename: Path to load the configuration from
        """
        with open(filename, 'r') as f:
            config = json.load(f)
        
        # Load light sources
        self.light_sources = []
        for light_data in config.get('light_sources', []):
            # Convert tuples back from lists
            light_data['position'] = tuple(light_data['position'])
            light_data['color'] = tuple(light_data['color'])
            if 'direction' in light_data:
                light_data['direction'] = tuple(light_data['direction'])
            
            self.light_sources.append(LightSource(**light_data))
        
        # Load material
        if 'material' in config:
            material_data = config['material']
            material_data['diffuse'] = tuple(material_data['diffuse'])
            material_data['specular'] = tuple(material_data['specular'])
            
            self.material = MaterialProperties(**material_data)


def create_lighting_manager() -> LightingManager:
    """
    Create a new lighting manager instance
    
    :return: New lighting manager
    """
    return LightingManager()
