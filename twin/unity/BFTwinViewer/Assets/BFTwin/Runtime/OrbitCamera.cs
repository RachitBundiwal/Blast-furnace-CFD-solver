// Camera presets framed from the mesh bounds and mouse control (driven by the HUD's IMGUI events, so it works with
// either input handler): 2D = orthographic front view of the section, 3D = perspective orbit around the cutaway.
using UnityEngine;

namespace BFTwin.Runtime
{
    [RequireComponent(typeof(Camera))]
    public sealed class OrbitCamera : MonoBehaviour
    {
        public const float Fov = 30, StartYaw = -45, StartPitch = 25;     // 3D: looking into the removed wedge, 25 degrees down
        public Camera Cam;
        Bounds flat = new Bounds(Vector3.zero, Vector3.one), solid = new Bounds(Vector3.zero, Vector3.one);
        Vector3 target;
        float yaw, pitch, distance = 10;
        bool threeD;

        void Awake()
        {
            Cam = GetComponent<Camera>();
            Cam.clearFlags = CameraClearFlags.SolidColor;
            Cam.backgroundColor = new Color(0.3f, 0.31f, 0.33f);              // mid grey: Turbo's near-black low end stays visible
            Preset(false);
        }

        public void SetBounds(Bounds section, Bounds cutaway) { flat = section; solid = cutaway; }

        /// <summary>Frames the section (2D) or the cutaway (3D) in the screen area between the HUD panels.</summary>
        public void Preset(bool is3D)
        {
            threeD = is3D;
            float aspect = Mathf.Max(0.05f, Cam.aspect * Hud.FreeFraction);
            Cam.orthographic = !is3D;
            if (!is3D)
            {
                target = flat.center;
                Cam.orthographicSize = 1.06f * Mathf.Max(flat.extents.y, flat.extents.x / aspect);
                distance = 2 * flat.extents.magnitude + 1;
            }
            else
            {
                (yaw, pitch, target) = (StartYaw, StartPitch, solid.center);
                Cam.fieldOfView = Fov;
                float half = Fov * Mathf.Deg2Rad / 2, across = Mathf.Atan(Mathf.Tan(half) * aspect);
                distance = 0.9f * solid.extents.magnitude / Mathf.Sin(Mathf.Min(half, across));
            }
            Apply();
        }

        void Apply()
        {
            var rot = threeD ? Quaternion.Euler(pitch, yaw, 0) : Quaternion.identity;
            transform.SetPositionAndRotation(target - rot * Vector3.forward * distance, rot);
            float size = Mathf.Max(flat.extents.magnitude, solid.extents.magnitude);
            Cam.nearClipPlane = threeD ? Mathf.Max(0.05f, 0.02f * distance) : 0.05f;
            Cam.farClipPlane = distance + 4 * size;
        }

        /// <summary>Mouse drag in screen pixels: button 0 orbits in 3D (pans in 2D), buttons 1 and 2 pan.</summary>
        public void Drag(int button, Vector2 d)
        {
            if (button == 0 && threeD) { yaw += 0.3f * d.x; pitch = Mathf.Clamp(pitch + 0.3f * d.y, -89, 89); }
            else
            {
                float perPixel = 2 * (threeD ? distance * Mathf.Tan(Fov * Mathf.Deg2Rad / 2) : Cam.orthographicSize) / Mathf.Max(1, Screen.height);
                target += (transform.up * d.y - transform.right * d.x) * perPixel;
            }
            Apply();
        }

        /// <summary>Wheel: positive steps zoom out.</summary>
        public void Zoom(float steps)
        {
            float f = Mathf.Clamp(Mathf.Pow(1.05f, steps), 0.5f, 2);
            if (threeD) distance *= f; else Cam.orthographicSize *= f;
            Apply();
        }
    }
}
