// Shared by BFTwinUnlit and BFTwinUnlitTransparent: vertex colour x _Color, no lighting. Vertex colours are sRGB
// values, so a linear-space project converts them (material colours are converted by Unity).
#include "UnityCG.cginc"

float4 _Color;

struct appdata { float4 vertex : POSITION; float4 color : COLOR; };
struct v2f { float4 pos : SV_POSITION; float4 color : COLOR; };

v2f vert(appdata v)
{
    v2f o;
    o.pos = UnityObjectToClipPos(v.vertex);
    o.color = v.color;
#ifndef UNITY_COLORSPACE_GAMMA
    o.color.rgb = GammaToLinearSpace(o.color.rgb);
#endif
    o.color *= _Color;
    return o;
}

float4 frag(v2f i) : SV_Target { return i.color; }
