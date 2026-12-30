import { useEffect, useState } from "react";
import { useT } from "../i18n";
import { Badge } from "../design";
import { getCloudState } from "./cloudApi";

export function CloudWorkbenchBadge() {
  const t = useT();
  const [isCloud, setIsCloud] = useState(false);
  useEffect(() => {
    let cancelled = false;
    getCloudState()
      .then((state) => {
        if (!cancelled) setIsCloud(state.is_cloud_workbench);
      })
      .catch(() => {
        /* The indicator is optional; ignore unreachable backends. */
      });
    return () => {
      cancelled = true;
    };
  }, []);
  return isCloud ? <Badge tone="blue">{t("Cloud workbench")}</Badge> : null;
}
