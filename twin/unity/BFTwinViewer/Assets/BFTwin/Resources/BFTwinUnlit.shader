// Opaque unlit vertex colours, both sides (field meshes, markers, cohesive-zone lines). Loaded with Resources.Load.
Shader "BFTwin/Unlit"
{
    Properties { _Color ("Color", Color) = (1, 1, 1, 1) }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Cull Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "BFTwinCommon.cginc"
            ENDCG
        }
    }
}
