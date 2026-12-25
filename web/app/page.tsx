import { preconnect, preload } from "react-dom";
import { API } from "./api";
import Navigator from "./navigator";

export default function Page() {
  preconnect(API, { crossOrigin: "anonymous" });
  preload(`${API}/floorplan`, { as: "image" });
  return <Navigator />;
}
