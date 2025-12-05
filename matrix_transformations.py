# matrix_transformations.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sympy as sp
from io import BytesIO
import base64

# Page configuration
st.set_page_config(
    page_title="Matrix Transformations App",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #0D47A1;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196F3;
        margin-bottom: 1rem;
    }
    .matrix-box {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #BDBDBD;
        font-family: monospace;
    }
    .stButton button {
        background-color: #2196F3;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class MatrixTransformationApp:
    def __init__(self):
        self.setup_sidebar()
        self.initialize_session_state()
        
    def setup_sidebar(self):
        """Setup sidebar navigation and controls"""
        with st.sidebar:
            st.title("🔷 Matrix Transformations")
            st.markdown("---")
            
            # Transformation type selection
            self.transformation_type = st.selectbox(
                "Select Transformation",
                ["Translation", "Scaling", "Rotation", "Shearing", "Reflection", "All Transformations"]
            )
            
            # Input point
            st.markdown("### Input Point")
            col1, col2 = st.columns(2)
            with col1:
                self.x = st.number_input("X coordinate", value=3.0, step=0.5)
            with col2:
                self.y = st.number_input("Y coordinate", value=2.0, step=0.5)
            
            # Transformation parameters
            st.markdown("### Transformation Parameters")
            
            if self.transformation_type == "Translation":
                col1, col2 = st.columns(2)
                with col1:
                    self.tx = st.number_input("Translation X (tx)", value=2.0, step=0.5)
                with col2:
                    self.ty = st.number_input("Translation Y (ty)", value=1.0, step=0.5)
                    
            elif self.transformation_type == "Scaling":
                col1, col2 = st.columns(2)
                with col1:
                    self.sx = st.number_input("Scale X (sx)", value=1.5, step=0.1)
                with col2:
                    self.sy = st.number_input("Scale Y (sy)", value=0.8, step=0.1)
                    
            elif self.transformation_type == "Rotation":
                self.angle = st.slider("Rotation Angle (degrees)", -180, 180, 45)
                self.rotation_center = st.radio("Rotation Center", ["Origin", "Custom"])
                if self.rotation_center == "Custom":
                    col1, col2 = st.columns(2)
                    with col1:
                        self.cx = st.number_input("Center X", value=1.0, step=0.5)
                    with col2:
                        self.cy = st.number_input("Center Y", value=1.0, step=0.5)
                        
            elif self.transformation_type == "Shearing":
                col1, col2 = st.columns(2)
                with col1:
                    self.shx = st.number_input("Shear X (shx)", value=0.5, step=0.1)
                with col2:
                    self.shy = st.number_input("Shear Y (shy)", value=0.3, step=0.1)
                    
            elif self.transformation_type == "Reflection":
                self.reflection_type = st.selectbox(
                    "Reflection Axis",
                    ["X-axis", "Y-axis", "Line y = x", "Line y = -x", "Custom Line"]
                )
                if self.reflection_type == "Custom Line":
                    col1, col2 = st.columns(2)
                    with col1:
                        self.line_a = st.number_input("Line coefficient a", value=1.0, step=0.1)
                    with col2:
                        self.line_b = st.number_input("Line coefficient b", value=1.0, step=0.1)
            
            st.markdown("---")
            st.markdown("### Visualization Options")
            self.show_grid = st.checkbox("Show Grid", value=True)
            self.show_arrows = st.checkbox("Show Transformation Arrows", value=True)
            
            st.markdown("---")
            if st.button("🔄 Reset All", use_container_width=True):
                st.session_state.clear()
                st.rerun()
    
    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'history' not in st.session_state:
            st.session_state.history = []
        if 'points' not in st.session_state:
            st.session_state.points = []
    
    def translation_matrix(self, tx, ty):
        """Create 2D translation matrix"""
        return np.array([
            [1, 0, tx],
            [0, 1, ty],
            [0, 0, 1]
        ])
    
    def scaling_matrix(self, sx, sy):
        """Create 2D scaling matrix"""
        return np.array([
            [sx, 0, 0],
            [0, sy, 0],
            [0, 0, 1]
        ])
    
    def rotation_matrix(self, angle_deg):
        """Create 2D rotation matrix"""
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        return np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
    
    def shearing_matrix(self, shx, shy):
        """Create 2D shearing matrix"""
        return np.array([
            [1, shx, 0],
            [shy, 1, 0],
            [0, 0, 1]
        ])
    
    def reflection_matrix(self, reflection_type, a=1, b=1):
        """Create 2D reflection matrix"""
        if reflection_type == "X-axis":
            return np.array([
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, 1]
            ])
        elif reflection_type == "Y-axis":
            return np.array([
                [-1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ])
        elif reflection_type == "Line y = x":
            return np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 1]
            ])
        elif reflection_type == "Line y = -x":
            return np.array([
                [0, -1, 0],
                [-1, 0, 0],
                [0, 0, 1]
            ])
        elif reflection_type == "Custom Line":
            # Reflection about line: ax + by = 0
            denom = a**2 + b**2
            return np.array([
                [(b**2 - a**2)/denom, (-2*a*b)/denom, 0],
                [(-2*a*b)/denom, (a**2 - b**2)/denom, 0],
                [0, 0, 1]
            ])
    
    def apply_transformation(self, point, matrix):
        """Apply transformation matrix to a point"""
        # Convert point to homogeneous coordinates
        point_homogeneous = np.array([point[0], point[1], 1])
        # Apply transformation
        transformed_homogeneous = matrix @ point_homogeneous
        # Convert back to Cartesian coordinates
        return transformed_homogeneous[:2]
    
    def plot_transformation(self, original, transformed, transformation_name, params=None):
        """Create visualization of the transformation"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Set limits
        all_points = np.vstack([original, transformed])
        min_val = np.min(all_points) - 1
        max_val = np.max(all_points) + 1
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        
        # Add grid
        if self.show_grid:
            ax.grid(True, alpha=0.3, linestyle='--')
        
        # Plot axes
        ax.axhline(y=0, color='black', alpha=0.3)
        ax.axvline(x=0, color='black', alpha=0.3)
        
        # Plot original point
        ax.scatter(original[0], original[1], color='blue', s=100, label='Original', zorder=5)
        ax.text(original[0] + 0.1, original[1] + 0.1, f'({original[0]:.1f}, {original[1]:.1f})', 
                color='blue', fontsize=10)
        
        # Plot transformed point
        ax.scatter(transformed[0], transformed[1], color='red', s=100, label='Transformed', zorder=5)
        ax.text(transformed[0] + 0.1, transformed[1] + 0.1, 
                f'({transformed[0]:.1f}, {transformed[1]:.1f})', color='red', fontsize=10)
        
        # Draw arrow from original to transformed
        if self.show_arrows:
            ax.arrow(original[0], original[1], 
                    transformed[0] - original[0], 
                    transformed[1] - original[1],
                    head_width=0.1, head_length=0.1, 
                    fc='green', ec='green', alpha=0.7, linestyle='--')
        
        # Add title and labels
        ax.set_title(f'{transformation_name} Transformation', fontsize=14, fontweight='bold')
        ax.set_xlabel('X-axis', fontsize=12)
        ax.set_ylabel('Y-axis', fontsize=12)
        
        # Add legend
        ax.legend(loc='upper right')
        
        # Add transformation info box
        if params:
            info_text = "\n".join([f"{k}: {v}" for k, v in params.items()])
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_aspect('equal', adjustable='box')
        return fig
    
    def format_matrix(self, matrix):
        """Format matrix for display"""
        return sp.Matrix(matrix)
    
    def display_transformation_info(self, matrix, original, transformed, transformation_name):
        """Display transformation information"""
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            st.markdown("#### Original Point")
            st.latex(f"P = \\begin{{bmatrix}} {original[0]} \\\\ {original[1]} \\end{{bmatrix}}")
        
        with col2:
            st.markdown("#### Transformed Point")
            st.latex(f"P' = \\begin{{bmatrix}} {transformed[0]:.3f} \\\\ {transformed[1]:.3f} \\end{{bmatrix}}")
        
        with col3:
            st.markdown("#### Transformation Matrix")
            st.latex(f"M = {sp.latex(self.format_matrix(matrix))}")
    
    def save_to_history(self, transformation_data):
        """Save transformation to history"""
        st.session_state.history.append(transformation_data)
    
    def display_history(self):
        """Display transformation history"""
        if st.session_state.history:
            st.markdown("### 📜 Transformation History")
            for i, record in enumerate(st.session_state.history[-5:], 1):  # Show last 5
                with st.expander(f"Transformation {i}: {record['type']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Original:** ({record['original'][0]:.2f}, {record['original'][1]:.2f})")
                    with col2:
                        st.write(f"**Transformed:** ({record['transformed'][0]:.2f}, {record['transformed'][1]:.2f})")
                    st.write(f"**Matrix:**")
                    st.latex(sp.latex(self.format_matrix(record['matrix'])))
    
    def perform_transformation(self):
        """Perform the selected transformation"""
        original_point = np.array([self.x, self.y])
        
        if self.transformation_type == "Translation":
            matrix = self.translation_matrix(self.tx, self.ty)
            params = {"tx": self.tx, "ty": self.ty}
            
        elif self.transformation_type == "Scaling":
            matrix = self.scaling_matrix(self.sx, self.sy)
            params = {"sx": self.sx, "sy": self.sy}
            
        elif self.transformation_type == "Rotation":
            if self.rotation_center == "Origin":
                matrix = self.rotation_matrix(self.angle)
                params = {"angle": f"{self.angle}°", "center": "Origin"}
            else:
                # Translate to origin, rotate, translate back
                T1 = self.translation_matrix(-self.cx, -self.cy)
                R = self.rotation_matrix(self.angle)
                T2 = self.translation_matrix(self.cx, self.cy)
                matrix = T2 @ R @ T1
                params = {"angle": f"{self.angle}°", "center": f"({self.cx}, {self.cy})"}
                
        elif self.transformation_type == "Shearing":
            matrix = self.shearing_matrix(self.shx, self.shy)
            params = {"shx": self.shx, "shy": self.shy}
            
        elif self.transformation_type == "Reflection":
            matrix = self.reflection_matrix(self.reflection_type, 
                                          getattr(self, 'line_a', 1), 
                                          getattr(self, 'line_b', 1))
            params = {"type": self.reflection_type}
            
        else:  # All Transformations
            return self.perform_all_transformations(original_point)
        
        # Apply transformation
        transformed_point = self.apply_transformation(original_point, matrix)
        
        # Save to history
        self.save_to_history({
            'type': self.transformation_type,
            'original': original_point,
            'transformed': transformed_point,
            'matrix': matrix,
            'params': params
        })
        
        return original_point, transformed_point, matrix, params
    
    def perform_all_transformations(self, original_point):
        """Perform all transformations sequentially"""
        st.markdown("### 🔄 All Transformations Applied Sequentially")
        
        transformations = [
            ("Translation", self.translation_matrix(self.tx, self.ty), 
             {"tx": self.tx, "ty": self.ty}),
            ("Scaling", self.scaling_matrix(self.sx, self.sy), 
             {"sx": self.sx, "sy": self.sy}),
            ("Rotation", self.rotation_matrix(self.angle), 
             {"angle": f"{self.angle}°"}),
            ("Shearing", self.shearing_matrix(self.shx, self.shy), 
             {"shx": self.shx, "shy": self.shy}),
            ("Reflection", self.reflection_matrix("X-axis"), 
             {"type": "X-axis"})
        ]
        
        current_point = original_point.copy()
        all_points = [original_point]
        transformation_names = ["Original"]
        
        for name, matrix, params in transformations:
            current_point = self.apply_transformation(current_point, matrix)
            all_points.append(current_point.copy())
            transformation_names.append(name)
        
        # Create visualization for all transformations
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Set limits
        all_points_array = np.array(all_points)
        min_val = np.min(all_points_array) - 1
        max_val = np.max(all_points_array) + 1
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        
        # Add grid
        if self.show_grid:
            ax.grid(True, alpha=0.3, linestyle='--')
        
        # Plot axes
        ax.axhline(y=0, color='black', alpha=0.3)
        ax.axvline(x=0, color='black', alpha=0.3)
        
        # Plot all points
        colors = plt.cm.rainbow(np.linspace(0, 1, len(all_points)))
        for i, (point, name, color) in enumerate(zip(all_points, transformation_names, colors)):
            ax.scatter(point[0], point[1], color=color, s=100, zorder=5)
            ax.text(point[0] + 0.1, point[1] + 0.1, 
                   f'{name}\n({point[0]:.2f}, {point[1]:.2f})', 
                   fontsize=8, color=color)
            
            # Draw arrows between consecutive points
            if i > 0:
                prev_point = all_points[i-1]
                ax.arrow(prev_point[0], prev_point[1], 
                        point[0] - prev_point[0], 
                        point[1] - prev_point[1],
                        head_width=0.1, head_length=0.1, 
                        fc=color, ec=color, alpha=0.5, linestyle='--')
        
        ax.set_title('All Transformations Sequence', fontsize=14, fontweight='bold')
        ax.set_xlabel('X-axis', fontsize=12)
        ax.set_ylabel('Y-axis', fontsize=12)
        ax.set_aspect('equal', adjustable='box')
        
        st.pyplot(fig)
        
        # Display transformation sequence table
        st.markdown("#### Transformation Sequence")
        data = []
        for i, (name, point) in enumerate(zip(transformation_names, all_points)):
            data.append({
                "Step": i,
                "Transformation": name,
                "X": f"{point[0]:.3f}",
                "Y": f"{point[1]:.3f}"
            })
        
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        return original_point, all_points[-1], None, None
    
    def main(self):
        """Main application interface"""
        # Header
        st.markdown('<h1 class="main-header">🔷 Matrix Transformation Web Application</h1>', 
                   unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>Interactive 2D Matrix Transformations:</strong> This application demonstrates various matrix transformations 
        including translation, scaling, rotation, shearing, and reflection. Modify parameters in the sidebar 
        to see real-time transformations.
        </div>
        """, unsafe_allow_html=True)
        
        # Perform transformation
        original_point, transformed_point, matrix, params = self.perform_transformation()
        
        # Display results in tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualization", "📐 Matrix Details", "📚 Theory", "💾 Export"])
        
        with tab1:
            if self.transformation_type != "All Transformations":
                fig = self.plot_transformation(original_point, transformed_point, 
                                             self.transformation_type, params)
                st.pyplot(fig)
        
        with tab2:
            if self.transformation_type != "All Transformations":
                self.display_transformation_info(matrix, original_point, 
                                               transformed_point, self.transformation_type)
                
                # Matrix properties
                st.markdown("#### Matrix Properties")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Determinant", f"{np.linalg.det(matrix[:2, :2]):.3f}")
                with col2:
                    eigenvalues = np.linalg.eigvals(matrix[:2, :2])
                    st.write("Eigenvalues:", [f"{val:.3f}" for val in eigenvalues])
                with col3:
                    st.write("Rank:", np.linalg.matrix_rank(matrix))
        
        with tab3:
            st.markdown("### Matrix Transformation Theory")
            
            if self.transformation_type == "Translation":
                st.latex(r"""
                \text{Translation Matrix: } T = \begin{bmatrix}
                1 & 0 & t_x \\
                0 & 1 & t_y \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.markdown("""
                **Translation** moves every point of a figure or space by the same amount in a given direction.
                """)
                
            elif self.transformation_type == "Scaling":
                st.latex(r"""
                \text{Scaling Matrix: } S = \begin{bmatrix}
                s_x & 0 & 0 \\
                0 & s_y & 0 \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.markdown("""
                **Scaling** enlarges or shrinks objects by a scale factor. If scale factors are less than 1, 
                the object is reduced; if greater than 1, the object is enlarged.
                """)
                
            elif self.transformation_type == "Rotation":
                st.latex(r"""
                \text{Rotation Matrix: } R = \begin{bmatrix}
                \cos\theta & -\sin\theta & 0 \\
                \sin\theta & \cos\theta & 0 \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.markdown("""
                **Rotation** turns a figure around a fixed point (the center of rotation) through a given angle.
                Positive angles represent counter-clockwise rotation.
                """)
                
            elif self.transformation_type == "Shearing":
                st.latex(r"""
                \text{Shearing Matrix: } H = \begin{bmatrix}
                1 & sh_x & 0 \\
                sh_y & 1 & 0 \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.markdown("""
                **Shearing** slants the shape of an object along the x or y axis. 
                It preserves area but changes shape.
                """)
                
            elif self.transformation_type == "Reflection":
                st.latex(r"""
                \text{Reflection about x-axis: } M_x = \begin{bmatrix}
                1 & 0 & 0 \\
                0 & -1 & 0 \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.latex(r"""
                \text{Reflection about y-axis: } M_y = \begin{bmatrix}
                -1 & 0 & 0 \\
                0 & 1 & 0 \\
                0 & 0 & 1
                \end{bmatrix}
                """)
                st.markdown("""
                **Reflection** flips a figure over a line (the line of reflection) to create a mirror image.
                """)
        
        with tab4:
            st.markdown("### Export Results")
            
            if self.transformation_type != "All Transformations":
                # Create downloadable data
                data = {
                    "Transformation": [self.transformation_type],
                    "Original_X": [original_point[0]],
                    "Original_Y": [original_point[1]],
                    "Transformed_X": [transformed_point[0]],
                    "Transformed_Y": [transformed_point[1]],
                    "Matrix": [str(matrix)]
                }
                
                df = pd.DataFrame(data)
                
                # Download as CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv,
                    file_name="transformation_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                # Download matrix as text
                matrix_text = f"Transformation: {self.transformation_type}\n"
                matrix_text += f"Original Point: ({original_point[0]}, {original_point[1]})\n"
                matrix_text += f"Transformed Point: ({transformed_point[0]:.3f}, {transformed_point[1]:.3f})\n\n"
                matrix_text += "Transformation Matrix:\n"
                matrix_text += str(matrix)
                
                st.download_button(
                    label="📄 Download Matrix Details",
                    data=matrix_text,
                    file_name="matrix_details.txt",
                    mime="text/plain",
                    use_container_width=True
                )
        
        # Display history
        self.display_history()
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666;">
        <p><strong>Matrix Transformation Web Application</strong> | Created with Streamlit</p>
        <p>Features: Translation, Scaling, Rotation, Shearing, Reflection</p>
        </div>
        """, unsafe_allow_html=True)

# Run the application
if __name__ == "__main__":
    app = MatrixTransformationApp()
    app.main()