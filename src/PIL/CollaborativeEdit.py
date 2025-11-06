# Collaborative Image Editing and Version Control Framework
# This module provides support for real-time collaborative image editing across devices

from __future__ import annotations

import json
import time
import uuid
from typing import Dict, Any, List, Tuple, Optional, Sequence
from dataclasses import dataclass, asdict
from enum import Enum
from . import Image


class EditOperationType(Enum):
    """
    Types of image editing operations
    """
    CROP = "crop"
    RESIZE = "resize"
    FILTER = "filter"
    TEXT = "text"
    PASTE = "paste"
    ADJUST = "adjust"


@dataclass
class EditOperation:
    """
    Represents a single image editing operation
    """
    operation_id: str
    type: EditOperationType
    params: Dict[str, Any]
    timestamp: float
    user_id: str
    device_id: str
    dependencies: List[str] = None
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []
    
    def to_json(self) -> str:
        """Serialize operation to JSON"""
        data = asdict(self)
        data['type'] = self.type.value
        return json.dumps(data)
    
    @classmethod
    def from_json(cls, json_str: str) -> EditOperation:
        """Deserialize operation from JSON"""
        data = json.loads(json_str)
        data['type'] = EditOperationType(data['type'])
        return cls(**data)
    
    def apply(self, image: Image.Image) -> Image.Image:
        """
        Apply the operation to an image
        
        :param image: Input image
        :return: Modified image
        """
        if self.type == EditOperationType.CROP:
            return self._apply_crop(image)
        elif self.type == EditOperationType.RESIZE:
            return self._apply_resize(image)
        elif self.type == EditOperationType.FILTER:
            return self._apply_filter(image)
        elif self.type == EditOperationType.ADJUST:
            return self._apply_adjust(image)
        else:
            # Not implemented yet
            return image.copy()
    
    def _apply_crop(self, image: Image.Image) -> Image.Image:
        """Apply crop operation"""
        bbox = self.params.get('bbox', (0, 0, image.width, image.height))
        return image.crop(bbox)
    
    def _apply_resize(self, image: Image.Image) -> Image.Image:
        """Apply resize operation"""
        size = self.params.get('size', image.size)
        resample = self.params.get('resample', Image.Resampling.BICUBIC)
        return image.resize(size, resample=resample)
    
    def _apply_filter(self, image: Image.Image) -> Image.Image:
        """Apply filter operation"""
        from . import ImageFilter
        
        filter_name = self.params.get('filter', 'BLUR')
        filter_params = self.params.get('params', {})
        
        if filter_name == 'BLUR':
            radius = filter_params.get('radius', 2)
            return image.filter(ImageFilter.GaussianBlur(radius=radius))
        elif filter_name == 'CONTOUR':
            return image.filter(ImageFilter.CONTOUR)
        elif filter_name == 'DETAIL':
            return image.filter(ImageFilter.DETAIL)
        elif filter_name == 'EDGE_ENHANCE':
            return image.filter(ImageFilter.EDGE_ENHANCE)
        elif filter_name == 'SHARPEN':
            return image.filter(ImageFilter.SHARPEN)
        else:
            return image.copy()
    
    def _apply_adjust(self, image: Image.Image) -> Image.Image:
        """Apply color adjustment operation"""
        # Simple implementation for brightness/contrast adjustment
        brightness = self.params.get('brightness', 0)
        contrast = self.params.get('contrast', 0)
        
        if brightness == 0 and contrast == 0:
            return image.copy()
        
        # Convert to numpy array for adjustment
        img_array = np.array(image, dtype=np.float32)
        
        if contrast != 0:
            factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
            img_array = factor * (img_array - 128) + 128
        
        if brightness != 0:
            img_array += brightness
        
        # Clip to 0-255 range
        img_array = np.clip(img_array, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8), mode=image.mode)


class VersionNode:
    """
    Represents a node in the version tree
    """
    
    def __init__(self, operation: EditOperation, parent: Optional[VersionNode] = None):
        """
        Initialize a version node
        
        :param operation: Edit operation associated with this node
        :param parent: Parent node in the version tree
        """
        self.operation = operation
        self.parent = parent
        self.children: List[VersionNode] = []
        self.version_id: str = operation.operation_id
        
        if parent is not None:
            parent.children.append(self)
    
    def get_ancestors(self) -> List[VersionNode]:
        """Get all ancestors of this node"""
        ancestors = []
        node = self.parent
        while node is not None:
            ancestors.append(node)
            node = node.parent
        return ancestors[::-1]  # Return in chronological order
    
    def get_full_history(self) -> List[EditOperation]:
        """Get the full history of operations leading to this node"""
        ancestors = self.get_ancestors()
        history = [node.operation for node in ancestors]
        history.append(self.operation)
        return history


class VersionTree:
    """
    Manages the version history as a tree structure
    """
    
    def __init__(self):
        """Initialize the version tree"""
        self.root: Optional[VersionNode] = None
        self.head: Optional[VersionNode] = None
        self.nodes: Dict[str, VersionNode] = {}  # Map version_id to node
    
    def add_operation(self, operation: EditOperation) -> VersionNode:
        """
        Add a new operation to the version tree
        
        :param operation: Edit operation to add
        :return: Newly created version node
        """
        # Find parent nodes based on dependencies
        parent_nodes = []
        for dep_id in operation.dependencies:
            if dep_id in self.nodes:
                parent_nodes.append(self.nodes[dep_id])
        
        if not parent_nodes:
            # No dependencies - add as root or child of head
            if self.head is None:
                # First operation
                node = VersionNode(operation)
                self.root = node
                self.head = node
            else:
                # Add as child of current head
                node = VersionNode(operation, parent=self.head)
                self.head = node
        else:
            # Multiple parents - this creates a branch
            node = VersionNode(operation, parent=parent_nodes[0])
            # For multiple parents, we'd need a more sophisticated approach
        
        self.nodes[node.version_id] = node
        return node
    
    def get_version(self, version_id: str) -> Optional[VersionNode]:
        """Get a specific version node by ID"""
        return self.nodes.get(version_id)
    
    def checkout(self, version_id: str, base_image: Image.Image) -> Image.Image:
        """
        Checkout a specific version
        
        :param version_id: Version ID to checkout
        :param base_image: Original base image
        :return: Image at the specified version
        """
        node = self.get_version(version_id)
        if node is None:
            return base_image.copy()
        
        # Apply all operations from root to this node
        history = node.get_full_history()
        result = base_image.copy()
        
        for operation in history:
            result = operation.apply(result)
        
        return result
    
    def merge(self, source_version: str, target_version: str) -> str:
        """
        Merge two versions
        
        :param source_version: Source version ID
        :param target_version: Target version ID
        :return: New version ID after merge
        """
        # Simple merge implementation - in real world, this would use CRDT
        source_node = self.get_version(source_version)
        target_node = self.get_version(target_version)
        
        if source_node is None or target_node is None:
            raise ValueError("Invalid version IDs")
        
        # Create a merge operation
        merge_op = EditOperation(
            operation_id=str(uuid.uuid4()),
            type=EditOperationType.ADJUST,  # Dummy operation type for merge
            params={"merge_source": source_version, "merge_target": target_version},
            timestamp=time.time(),
            user_id="system",
            device_id="system",
            dependencies=[source_version, target_version]
        )
        
        # Add merge operation to the tree
        merge_node = self.add_operation(merge_op)
        
        return merge_node.version_id


class CRDTEngine:
    """
    Conflict-free Replicated Data Type engine for resolving concurrent edits
    """
    
    def __init__(self):
        """Initialize the CRDT engine"""
        self.operations: Dict[str, EditOperation] = {}  # Operation ID to operation
        self.dependencies: Dict[str, List[str]] = {}  # Operation ID to dependencies
        self.clock: Dict[str, int] = {}  # Vector clock for each device
    
    def add_operation(self, operation: EditOperation) -> bool:
        """
        Add an operation to the CRDT set
        
        :param operation: Edit operation to add
        :return: True if operation was added, False if it's a duplicate
        """
        if operation.operation_id in self.operations:
            return False
        
        # Update vector clock
        device_id = operation.device_id
        if device_id not in self.clock:
            self.clock[device_id] = 0
        
        self.clock[device_id] += 1
        
        self.operations[operation.operation_id] = operation
        self.dependencies[operation.operation_id] = operation.dependencies.copy()
        
        return True
    
    def resolve_conflicts(self, operations: List[EditOperation]) -> List[EditOperation]:
        """
        Resolve conflicts between operations
        
        :param operations: List of operations to resolve
        :return: Ordered list of operations with conflicts resolved
        """
        # Simple conflict resolution based on timestamp and user priority
        # In real world, this would use a more sophisticated CRDT algorithm
        
        # Sort operations by timestamp (ascending)
        sorted_ops = sorted(operations, key=lambda op: op.timestamp)
        
        return sorted_ops


class CollaborativeSession:
    """
    Manages a collaborative editing session
    """
    
    def __init__(self, session_id: str, base_image: Image.Image):
        """
        Initialize a collaborative session
        
        :param session_id: Unique session ID
        :param base_image: Original base image
        """
        self.session_id = session_id
        self.base_image = base_image.copy()
        self.version_tree = VersionTree()
        self.crdt_engine = CRDTEngine()
        self.participants: Dict[str, str] = {}  # user_id to device_id
    
    def add_participant(self, user_id: str, device_id: str):
        """Add a participant to the session"""
        self.participants[user_id] = device_id
    
    def remove_participant(self, user_id: str):
        """Remove a participant from the session"""
        if user_id in self.participants:
            del self.participants[user_id]
    
    def apply_operation(self, operation: EditOperation) -> Tuple[Image.Image, str]:
        """
        Apply an operation to the session
        
        :param operation: Edit operation to apply
        :return: Tuple of (updated_image, new_version_id)
        """
        # Add to CRDT engine
        self.crdt_engine.add_operation(operation)
        
        # Add to version tree
        version_node = self.version_tree.add_operation(operation)
        
        # Apply operation to get the latest image
        latest_image = self.version_tree.checkout(version_node.version_id, self.base_image)
        
        return latest_image, version_node.version_id
    
    def get_latest_version(self) -> Tuple[Image.Image, str]:
        """
        Get the latest version of the image
        
        :return: Tuple of (latest_image, version_id)
        """
        if self.version_tree.head is None:
            return self.base_image.copy(), "base"
        
        latest_image = self.version_tree.checkout(self.version_tree.head.version_id, self.base_image)
        return latest_image, self.version_tree.head.version_id
    
    def export_history(self) -> str:
        """
        Export the complete edit history as a JSON script
        
        :return: JSON string containing all operations
        """
        if self.version_tree.head is None:
            return json.dumps({"session_id": self.session_id, "operations": []})
        
        history = self.version_tree.head.get_full_history()
        operations_json = [json.loads(op.to_json()) for op in history]
        
        return json.dumps({
            "session_id": self.session_id,
            "base_image_info": {
                "size": self.base_image.size,
                "mode": self.base_image.mode
            },
            "operations": operations_json
        }, indent=2)


def create_session(session_id: str, base_image: Image.Image) -> CollaborativeSession:
    """
    Create a new collaborative editing session
    
    :param session_id: Unique session ID
    :param base_image: Original base image
    :return: New collaborative session
    """
    return CollaborativeSession(session_id, base_image)
